# ChestMNIST 1-RF TPU Optimization & PneumoniaMNIST Baseline Report

**Repository:** `tiny-rflow`  
**Environment:** `torch-tpu` conda environment (`Python 3.13`, `torch 2.15.0+cpu`, `libtpu 0.0.54`, `medmnist 3.0.2`, `scikit-learn 1.10.0`)  
**Hardware:** Single TPU device (`torch.accelerator.device_count() == 1`, `2048×2048 bfloat16` matmul: `0.055 ms` / `312.6 TFLOPS`)  
**Scope:** TorchTPU performance profiling and optimization for unconditional 1-Rectified Flow (`1-RF`) on `ChestMNIST` (`1×64×64`), followed by `PneumoniaMNIST` in-domain and `ChestMNIST -> PneumoniaMNIST` zero-shot classification baselines prior to Rectified Flow Test-Time Adaptation (TTA).

---

## 1. Part 1: ChestMNIST 1-RF TPU Training & Optimization

### 1.1 Baseline Performance & Profiling
Running the initial `configs/chestmnist_tpu.yaml` (`dtype: fp32`, `batch_size: 128`, `compile: true`, 4 DataLoader workers with PIL `ToTensor` + `Normalize`) for 200 steps yielded:
- **Steady-state throughput:** `~3,345 samples/s` (`~38.2 ms/step`)
- **200-step wall time (including compilation):** `59.37s` (`11,946` compilation cache requests, `147` compilations)

Per-stage profiling (50 steady-state steps with `sync_device()` between stages, `52.85 ms/step` total unpipelined):

| Stage | Time (ms/step) | Share |
|---|---:|---:|
| `data` (DataLoader + PIL) | `0.95` | `1.8%` |
| `h2d` (CPU -> TPU) | `2.73` | `5.2%` |
| `fwd` (compiled model + eager loss) | `21.10` | `39.9%` |
| `bwd` | `18.38` | `34.8%` |
| `clip` (`clip_grad_norm_`) | `2.69` | `5.1%` |
| `opt` (`AdamW.step`) | `5.36` | `10.1%` |
| `ema` (`update_ema`) | `1.64` | `3.1%` |

### 1.2 Microbenchmark Findings
Synthetic TPU microbenchmarks identified the main bottlenecks and compiler behaviors:
1. **`fp32` vs. native `bf16`:** Switching `TimeUNet` from `fp32` (`38.06 ms/step`, `3,362.7 samples/s`) to `bf16` (`27.96 ms/step`, `4,578.0 samples/s`) improved throughput by **+36%** at `batch_size=128`.
2. **Uncompiled loss ops outside `torch.compile(model)`:** `rectified_flow_loss` (`randn_like`, `sample_timesteps`, `xt`, `target_v`, `F.mse_loss`) executed as eager TorchTPU ops every step. Compiling the full loss + model forward together (`compiled_loss_fn + AdamW` at `bs=128, bf16`) reduced step time from `27.96 ms` to **`20.85 ms/step`** (`~6,139 samples/s`).
3. **Batch size scaling (`bf16`):** `bs=256` reached `55.37 ms/step` (`4,623.7 samples/s`) and `bs=512` reached `99.68 ms/step` (`5,136.6 samples/s`).
4. **`AdamW` `foreach`:** `AdamW(foreach=True)` took `3.630 ms/step` vs. `46.701 ms/step` for `foreach=False`.
5. **Pitfalls encountered & fixed:**
   - **Device index mismatch:** `x1.device` (`tpu:0`) `!= device` (`tpu`) caused an unwanted `.to(dtype=bf16)` cast before normalization; fixed to `x1.device.type != device.type`.
   - **`torch._dynamo` `storage_offset()` recompilations:** Yielding sliced views from a shuffled TPU tensor triggered `recompile_limit (8)` on `x1_in.storage_offset()` and fell back to eager (`~2,785 samples/s`). Adding `.clone()` on each yielded batch kept `storage_offset() == 0` and restored full compiled speed.

### 1.3 Implemented Optimizations
- **[configs/chestmnist_tpu.yaml](../configs/chestmnist_tpu.yaml):** Updated `dtype: fp32` -> `dtype: bf16` and `batch_size: 128` -> `batch_size: 256`.
- **[scripts/train.py](../scripts/train.py):**
  - Added `_TPUResidentChestMNISTLoader` to preload `chestmnist_64.npz` (`78,468 × 1 × 64 × 64` `uint8`, ~321 MB) directly into TPU HBM, shuffle once per epoch via `index_select`, and yield `.clone()`d contiguous `uint8` batches.
  - Wrapped `uint8 -> bf16` normalization (`x1 * (1.0 / 127.5) - 1.0`) and `rectified_flow_loss` inside `torch.compile(_loss_step, backend="tpu")`.

### 1.4 Full 50-Epoch ChestMNIST 1-RF Results
```bash
conda run -n torch-tpu python -u scripts/train.py --config configs/chestmnist_tpu.yaml
```
- **Total wall time:** `14m 10s` (50 epochs, 306 steps/epoch)
- **Steady-state throughput:** `~4,800–5,097 samples/s` (`~15.4–16.3s/epoch`, **+45–52%** over the `3,345 samples/s` baseline)
- **Compilation cache:** `99.9%` hit rate (`2,164,677 / 2,165,176`)
- **Final epoch (50/50) average loss:** `0.05735`
- **Artifacts:**
  - Checkpoint: `outputs/chestmnist_tpu/chestmnist/ckpt_1rf.pt`
  - Sample grids: `outputs/chestmnist_tpu/chestmnist/samples_epoch_005.png` – `samples_epoch_050.png`
  - Curves & logs: `outputs/chestmnist_tpu/chestmnist/loss_curve.png`, `metrics.csv`, `step_metrics.csv`

---

## 2. Part 2: PneumoniaMNIST Classification Baselines

### 2.1 Pipeline & Architecture
To establish pre-TTA upper-bound (`in-domain`) and lower-bound (`zero-shot`) baselines, we added:
- **[rflow/classifier.py](../rflow/classifier.py):** `build_classifier` supporting `densenet121` and `resnet18` adapted for `1×64×64` radiographs (`3×3, stride=1, padding=1` stem + `nn.Identity()` maxpool), plus `compute_binary_metrics` and `compute_multilabel_auroc`.
- **[scripts/eval_pneumonia_baseline.py](../scripts/eval_pneumonia_baseline.py):** Trains and evaluates `--mode in-domain` (`PneumoniaMNIST -> PneumoniaMNIST`) and `--mode zero-shot` (`ChestMNIST -> PneumoniaMNIST`, evaluating ChestMNIST `pneumonia` head index `6`), using `[-1, 1]` normalization matching `TimeUNet`.
- **[tests/test_pneumonia_baseline.py](../tests/test_pneumonia_baseline.py):** Unit and CPU synthetic smoke tests (`3/3` passed via `python -m unittest -v tests/test_pneumonia_baseline.py`).

### 2.2 TorchTPU `BatchNorm2d` Diagnostic & Fix
Initial `in-domain` runs on TPU produced `AUROC = 0.8759` (`densenet121`) / `0.7476` (`resnet18`) with `Sens = 0.0000`, `Spec = 1.0000`, and `F1 = 0.0000` at threshold `0.50`. Inspecting `ckpt_classifier.pt` revealed:
```text
bn1.running_mean: tensor([0., 0., 0., 0., 0.], dtype=torch.bfloat16)
bn1.running_var:  tensor([1., 1., 1., 1., 1.], dtype=torch.bfloat16)
bn1.num_batches_tracked: tensor(252)
```
A minimal isolated test confirmed that `torch_tpu` (`torch 2.15.0+cpu`, `libtpu 0.0.54`) did not update `BatchNorm2d.running_mean` or `running_var` in-place during `train()` even in `fp32` eager mode.

**Fix:** Added `refresh_bn_stats(...)` in [scripts/eval_pneumonia_baseline.py](../scripts/eval_pneumonia_baseline.py) to compute exact dataset-wide `running_mean` and unbiased `running_var` across all `BatchNorm2d` layers via `register_forward_pre_hook` before validation and checkpointing.

### 2.3 Baseline Results (`1×64×64`, `bf16`, `compile=True`, 20 epochs)

| Backbone | Mode | ChestMNIST Test (Mean / Pneu AUROC) | PneumoniaMNIST Val AUROC (@0.50) | PneumoniaMNIST Test AUROC | PneumoniaMNIST Test AUPRC | Test Acc / F1 (@0.50) | Test Acc / F1 (val-opt thr) |
|---|---|---:|---:|---:|---:|---:|---:|
| `densenet121` | `in-domain` | — | `0.9981` | `0.9607` | `0.9534` | `0.8846` / `0.9153` | `0.8814` / `0.9131` (`@0.45`) |
| `densenet121` | `zero-shot` | `0.7772` / `0.7216` | `0.8600` | `0.8615` | `0.9076` | `0.3750` / `0.0000` | `0.3750` / `0.0000` (`@0.05`) |
| `resnet18` | `in-domain` | — | `0.9946` | `0.9578` | `0.9678` | `0.8478` / `0.8902` | `0.8718` / `0.9057` (`@0.70`) |
| `resnet18` | `zero-shot` | `0.7763` / `0.7073` | `0.9541` | `0.9668` | `0.9796` | `0.3750` / `0.0000` | `0.3766` / `0.0051` (`@0.05`) |

### 2.4 Key Takeaways for Rectified Flow TTA
1. **Domain-shift gap on `densenet121`:** Zero-shot `ChestMNIST -> PneumoniaMNIST` (`0.8615` test AUROC) trails the in-domain `densenet121` upper bound (`0.9607` test AUROC) by **~9.9 AUROC points**, providing a clear target for `ChestMNIST -> PneumoniaMNIST` Rectified Flow TTA.
2. **Prevalence & probability calibration:** Because `ChestMNIST` has ~1.8% positive `pneumonia` prevalence, zero-shot models trained with standard `BCEWithLogitsLoss` (`--pos-weight none`) output probabilities below `0.50` (and mostly below `0.05`), yielding `F1 = 0.0000` at `@0.50` despite strong AUROC ranking (`0.8615` / `0.9668`). Threshold calibration or `--pos-weight auto` should be considered when evaluating thresholded metrics alongside AUROC.

---

## 3. Reproducibility Commands & Saved Artifacts

```bash
# 1. ChestMNIST 1-RF TPU training (50 epochs)
conda run -n torch-tpu python -u scripts/train.py --config configs/chestmnist_tpu.yaml

# 2. PneumoniaMNIST in-domain baselines
conda run -n torch-tpu python -u scripts/eval_pneumonia_baseline.py \
  --mode in-domain --arch densenet121 --device tpu --dtype bf16 --compile --epochs 20 \
  --out-dir ./outputs/pneumonia_indomain_densenet121
conda run -n torch-tpu python -u scripts/eval_pneumonia_baseline.py \
  --mode in-domain --arch resnet18 --device tpu --dtype bf16 --compile --epochs 20 \
  --out-dir ./outputs/pneumonia_indomain_resnet18

# 3. ChestMNIST -> PneumoniaMNIST zero-shot baselines
conda run -n torch-tpu python -u scripts/eval_pneumonia_baseline.py \
  --mode zero-shot --arch densenet121 --device tpu --dtype bf16 --compile --batch-size 256 --epochs 20 \
  --out-dir ./outputs/pneumonia_zeroshot_densenet121
conda run -n torch-tpu python -u scripts/eval_pneumonia_baseline.py \
  --mode zero-shot --arch resnet18 --device tpu --dtype bf16 --compile --batch-size 256 --epochs 20 \
  --out-dir ./outputs/pneumonia_zeroshot_resnet18
```

- **Checkpoints & metrics:**
  - `outputs/chestmnist_tpu/chestmnist/ckpt_1rf.pt`
  - `outputs/pneumonia_indomain_densenet121/{ckpt_classifier.pt,results.json}`
  - `outputs/pneumonia_indomain_resnet18/{ckpt_classifier.pt,results.json}`
  - `outputs/pneumonia_zeroshot_densenet121/{ckpt_classifier.pt,results.json}`
  - `outputs/pneumonia_zeroshot_resnet18/{ckpt_classifier.pt,results.json}`
