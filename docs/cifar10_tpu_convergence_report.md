# CIFAR-10 TPU Convergence Fix & Reflow Report

**Repository:** `tiny-rflow`  
**Environment:** `torch-tpu` conda environment (`Python 3.13.15`, `torch 2.15.0+cpu`, `torch_tpu 0.3.0`, `libtpu 0.0.54`)  
**Scope:** Root-cause analysis, minimal fixes preserving SVHN/MNIST `bf16` compatibility, and 1-RF + 2-RF Reflow results on CIFAR-10 (`3×32×32`).

---

## 1. Problem Statement & Observed Symptoms

When running CIFAR-10 training in optimized TPU mode using the original `configs/cifar10_tpu.yaml` (`device: tpu`, `dtype: bf16`, `compile: true`, `base_channels: 64`, `epochs: 50`):

- **Training metrics appeared healthy:** Loss decreased monotonically from `0.33561` (Epoch 1) to `0.14805` (Epoch 49) / `0.14824` (Epoch 50), running at `9,271–11,118 samples/s` (`~4.5–5.4s/epoch`, `99.9%` XLA compilation cache hit rate).
- **Generated images failed completely:** Both `samples_epoch_050.png` and `nfe_comparison.png` (Euler steps `1, 4, 10, 25, 50` with `cfg_scale=2.0`) showed pure colorful static noise with no recognizable structure.

---

## 2. Root-Cause Investigation

### 2.1 `model_state_dict` vs. `ema_state_dict` Diagnostic
Inspecting `outputs/cifar10_tpu/cifar10/ckpt_1rf.pt` and sampling from both state dicts on CPU revealed a stark divergence:

| State Dict | `out_conv.weight` max abs | Sample `min` / `max` | Sample `std` | Visual Behavior |
|---|---:|---:|---:|---|
| `model_state_dict` | `0.03564` | `-1.142` / `1.124` | `0.553` | Bounded `[-1, 1]` predictions |
| `ema_state_dict` | `0.01563` | `-3.982` / `3.205` | `0.866` | Unbounded Gaussian-like noise (`z0 std=0.996`) |

Because `save_sample_grid` (in `train.py`) and `sample.py` both evaluate `ema_model` (`ema_state_dict`), the output grids were sampling from an essentially untrained model.

### 2.2 Why EMA & Optimizer Updates Stalled in `bfloat16`
In the original `train.py`:
1. **Pure `bfloat16` model and EMA weights:** When `device.type == "tpu"` and `dtype == torch.bfloat16`, `train.py` cast `model = model.to(dtype=torch.bfloat16)` and immediately created `ema_model = deepcopy(model).eval()`, placing both master weights and EMA weights in `bfloat16`.
2. **EMA underflow (`decay = 0.999`):** `bfloat16` has only **7 mantissa bits** ($\epsilon \approx 2^{-7} \approx 0.0078125$). In `update_ema`:
   $$\text{ema}_p \leftarrow 0.999 \cdot \text{ema}_p + 0.001 \cdot p$$
   For typical parameter magnitudes ($|p| \sim 0.02\text{–}0.1$), the update increment $0.001 \cdot p$ is smaller than half a `bfloat16` ULP, so it rounds right back to $\text{ema}_p$. As a result, `ema_state_dict` stayed stuck near random initialization.
3. **AdamW underflow (`lr = 2e-4`):** Similarly, with `model` weights in `bfloat16`, `AdamW` parameter steps of $\pm 2\times 10^{-4}$ underflowed for weights with $|w| \gtrsim 0.05$, limiting fine-grained representation learning across the U-Net.

### 2.3 Why Naive `FP32 Weights + autocast("tpu", bfloat16)` Failed Under `torch.compile`
Removing `model.to(dtype=torch.bfloat16)` while keeping `dtype: bf16` (`torch.autocast("tpu", torch.bfloat16)`) and `compile: true` (`torch.compile(model, backend="tpu")`) triggered an FX-to-MLIR compilation error in `torch_tpu`:

```text
torch._dynamo.exc.BackendCompilerFailed: backend='tpu' raised:
RuntimeError: convolution(): expected input and weight to have the same dtype, got float32 and bfloat16
  File "rflow/model.py", line 35, in forward
    h = self.conv1(F.silu(self.norm1(x)))
```

`GroupNorm` promoted its output to `float32` inside `autocast`, while `Conv2d` weights were cast to `bfloat16`, causing a dtype mismatch in `torch_tpu`'s `torch.compile` lowering.

### 2.4 Additional TorchTPU Runtime & Reflow Bottlenecks
Two additional issues were identified and resolved during TPU execution:
1. **`torch.tpu.synchronize()` deprecation/restriction:** In `torch 2.15.0` / `torch_tpu 0.2.0–0.3.0`, calling `torch.tpu.synchronize()` directly raises `RuntimeError` and directs callers to `torch.accelerator.synchronize()`.
2. **Uncompiled Reflow pair generation:** In `train.py`, `generate_reflow_pairs` was called on the uncompiled `model` before `maybe_compile(...)`, causing 50,000-pair generation (`50` Heun steps) on TPU to stall for over 20 minutes.

---

## 3. Implemented Fixes

All changes were designed to fix CIFAR-10 convergence and Reflow throughput while **preserving full compatibility with `configs/svhn_tpu.yaml` and `configs/mnist_tpu.yaml`** (`dtype: bf16`, `compile: true`).

### 3.1 `rflow/device.py` — Framework-Compliant TPU Synchronization
Updated `sync_device` to use `torch.accelerator.synchronize()` when available, falling back to `torch.tpu.synchronize()` for older environments:

```python
elif device.type == "tpu":
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
        torch.accelerator.synchronize()
    elif hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
        torch.tpu.synchronize()
```

### 3.2 `train.py` — FP32 EMA & Compiled Reflow Pair Generation
1. **FP32 EMA regardless of training `dtype`:**
   - Kept `ema_model = deepcopy(model).float().eval()` in `float32`.
   - Updated `update_ema` to cast source parameters to `ema_p.dtype` (`[p.detach().to(dtype=ema_p.dtype) for ...]`), preventing EMA underflow even when `model` runs in `bfloat16` (as in `svhn_tpu.yaml` and `mnist_tpu.yaml`).
   - When `device.type == "tpu" and dtype == torch.bfloat16`, periodic `save_sample_grid` calls use a temporary `deepcopy(ema_model).to(dtype=dtype)` so `ema_model`'s FP32 weights are never mutated in-place.
2. **Compiled Reflow pair generation:**
   - Wrapped `reflow_model = maybe_compile(model, device, args.compile)` before calling `generate_reflow_pairs`, keeping `model` itself uncompiled for `deepcopy(model)` and `AdamW`.

### 3.3 `configs/cifar10_tpu.yaml` — FP32 Compute & Higher Capacity for CIFAR-10
Updated `configs/cifar10_tpu.yaml` (leaving SVHN and MNIST configs unchanged):
- `dtype: fp32` — eliminates both `AdamW` `bfloat16` underflow and the `GroupNorm`/`Conv2d` autocast mismatch under `torch.compile(backend="tpu")`.
- `base_channels: 128` (`36.21M` parameters, up from `64` / `9.06M`) — provides sufficient capacity for CIFAR-10's 10 diverse natural-image classes.
- `epochs: 100` — sufficient training budget (`39,000` optimizer steps at `batch_size: 128`).

---

## 4. Verification & Results

### 4.1 SVHN `bf16` Compatibility Smoke Test
Verified that `bf16` + `compile: true` configs remain intact after the `train.py` changes:
```bash
conda run -n torch-tpu python -u train.py \
  --config configs/svhn_tpu.yaml --synthetic --max-steps 5 --log-every 5 --no-plot
```
- **Result:** Passed (`exit code 0`), reaching `5,633.3 samples/s` after initial compilation.

### 4.2 1-RF CIFAR-10 Training (`100` Epochs, `fp32` + `compile=True`)
```bash
conda run --no-capture-output -n torch-tpu python -u train.py --config configs/cifar10_tpu.yaml
```
- **Epoch 1 (includes XLA compilation):** `loss=0.25844 | time=70.07s | 712.4 samples/s`
- **Steady state (Epochs 2–100):** `~8.0–8.3s/epoch` (`6,045–6,284 samples/s`), `99.9%` compilation cache hit rate (`1,623,154 / 1,623,316`)
- **Best / Final Loss:** `0.13721` at Epoch 99 (`0.13757` at Epoch 100)
- **Qualitative Output:** `outputs/cifar10_tpu/cifar10/samples_epoch_100.png` shows crisp, class-conditioned images across all 10 CIFAR-10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
- **1-RF NFE Sampling (`sample.py`, Euler, `cfg=2.0`):**
  - `steps= 1`: `0.002s`
  - `steps= 4`: `0.003s` (recognizable objects)
  - `steps=10`: `0.006s`
  - `steps=25`: `0.014s`
  - `steps=50`: `0.028s`

### 4.3 2-RF Reflow CIFAR-10 Training (`50,000` Pairs, `50` Epochs)
```bash
conda run --no-capture-output -n torch-tpu python -u train.py \
  --config configs/cifar10_tpu.yaml \
  --reflow-from outputs/cifar10_tpu/cifar10/ckpt_1rf.pt \
  --reflow-pairs 50000 --reflow-steps 50 --epochs 50 \
  --out-dir ./outputs/cifar10_tpu_2rf
```
- **Pair Generation + 50 Epochs:** Completed in ~13 minutes total (vs. >20 minutes stalled before compiling `reflow_model`).
- **Training Loss:** `0.00404` (Epoch 1, step 100) → `0.00162` (Epoch 50), steady-state `~5,885–6,359 samples/s` (`99.9%` compilation cache hit rate).
- **2-RF NFE Sampling (`sample.py`, Euler, `cfg=2.0`):**
  - `steps= 1` (`0.002s`): Recognizable CIFAR-10 objects in a single Euler step.
  - `steps= 4` (`0.003s`): Nearly indistinguishable from `25`/`50`-step samples.

---

## 5. Generated Artifacts

- **1-RF Outputs:**
  - `outputs/cifar10_tpu/cifar10/ckpt_1rf.pt`
  - `outputs/cifar10_tpu/cifar10/metrics.csv`, `step_metrics.csv`, `loss_curve.png`
  - `outputs/cifar10_tpu/cifar10/samples_epoch_100.png`
  - `outputs/cifar10_tpu/cifar10/nfe_comparison.png`
- **2-RF Reflow Outputs:**
  - `outputs/cifar10_tpu_2rf/cifar10/ckpt_2rf.pt`
  - `outputs/cifar10_tpu_2rf/cifar10/metrics.csv`, `step_metrics.csv`, `loss_curve.png`
  - `outputs/cifar10_tpu_2rf/cifar10/samples_epoch_050.png`
  - `outputs/cifar10_tpu_2rf/cifar10/nfe_comparison.png`
