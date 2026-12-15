# ChestMNIST 64×64 Rectified Flow (MPS) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable unconditional 1-Rectified Flow (1-RF) training and sampling on 1-channel `64×64` `ChestMNIST` radiographs on Apple Silicon (`mps`) in `tiny-rflow` as the generative backbone for Stage 1 of Approach 2.

**Architecture:** Extend `scripts/train.py` with a configurable `--image-size` (default `32` for backward compatibility) and a `chestmnist` dataset branch using `medmnist.ChestMNIST`, paired with a new `configs/chestmnist_mps.yaml` (`in_channels: 1`, `image_size: 64`, `num_classes: 0`, `device: mps`). Existing `rflow/model.py` (`TimeUNet`) and `rflow/flow.py` already support arbitrary `in_channels`, `num_classes=0` (unconditional), and `64×64` spatial resolution without architectural changes.

**Tech Stack:** Python (`torch-env` conda environment), PyTorch (MPS), `medmnist`, `torchvision`, `pytest`, `tiny-rflow`.

**Spec:** [approach2_feature_aligned_rf_tta_methods.md](file:///Users/mghifary/Work/Code/AI/tiny-rflow/docs/approach2_feature_aligned_rf_tta_methods.md) (Section 4, Stage 1).

## Global Constraints

- Always execute Python commands inside the `torch-env` conda environment (`conda run -n torch-env ...`); never use `base` or system Python.
- Preserve backward compatibility for all existing `3×32×32` configs (`cifar10_mps.yaml`, `mnist_mps.yaml`, `svhn_mps.yaml`, TPU configs): `--image-size` must default to `32` and `--in-channels` to `3`.
- Source RF model for Approach 2 Stage 1 is **unconditional** (`num_classes: 0`), **1-channel grayscale** (`in_channels: 1`), **`64×64`** (`image_size: 64`), normalized to `[-1, 1]`.
- Keep `drop_last=True` on DataLoaders for static batch shapes.

## Review Focus

- `ChestMNIST` returns labels of shape `(14,)` (multi-label `ndarray`/`uint8`), whereas `num_classes=0` ignores `y`: verify the DataLoader collate/batching does not fail when `y` is passed as `y_in = None` in `scripts/train.py`.
- `medmnist` PIL images at `size=64` are 1-channel (`L` mode): verify `transforms.Normalize((0.5,), (0.5,))` is used for `in_channels == 1` instead of 3-channel `(0.5, 0.5, 0.5)`, which raises a channel-count error.
- `save_sample_grid` and `generate_reflow_pairs` previously hardcoded `(in_channels, 32, 32)`: verify both use `(in_channels, image_size, image_size)` so `64×64` sampling and 2-RF reflow don't silently generate `32×32` tensors.
- `mps` `num_workers > 0` with `persistent_workers=True` on macOS: verify `chestmnist` DataLoader works cleanly on macOS `spawn` multiprocessing without pickling errors.
- Unconditional sampling (`num_classes: 0`) in `save_sample_grid`: verify `save_image` renders an `8×8` grayscale grid in `[0, 1]` without `cfg_scale` extrapolation errors.

---

### Task 1: Parameterize `image_size` in `scripts/train.py` & Add Unit Tests

**Files:**
- Modify: `scripts/train.py:43,86,182,198,250`
- Create: `tests/test_train_chestmnist.py`

**Interfaces:**
- Consumes: `rflow.model.TimeUNet`, `rflow.flow.rectified_flow_loss`, `rflow.flow.sample_ode`
- Produces: `--image-size` CLI/YAML flag in `scripts/train.py` (`parse_args()`), `save_sample_grid(..., image_size: int = 32)`

- [ ] **Step 1: Write the failing test for `64×64` synthetic 1-channel training & sample grid**

Create `tests/test_train_chestmnist.py`:
```python
import subprocess
import sys
from pathlib import Path
from PIL import Image


def test_train_synthetic_1ch_64x64_mps_or_cpu(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cmd = [
        sys.executable,
        "scripts/train.py",
        "--dataset", "chestmnist",
        "--synthetic",
        "--device", "cpu",
        "--in-channels", "1",
        "--image-size", "64",
        "--num-classes", "0",
        "--base-channels", "16",
        "--batch-size", "4",
        "--epochs", "1",
        "--max-steps", "2",
        "--sample-every", "1",
        "--sample-steps", "2",
        "--no-plot",
        "--out-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    sample_path = out_dir / "chestmnist" / "samples_ep001.png"
    assert sample_path.exists()
    with Image.open(sample_path) as im:
        # 8x8 grid of 64x64 images -> 512x512 (plus default 2px padding)
        assert im.width > 512 and im.height > 512
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n torch-env pytest tests/test_train_chestmnist.py::test_train_synthetic_1ch_64x64_mps_or_cpu -v`
Expected: FAIL with `unrecognized arguments: --image-size 64`

- [ ] **Step 3: Add `--image-size` to `scripts/train.py`**

In `scripts/train.py`:
1. Add `p.add_argument("--image-size", type=int, default=32)` in `parse_args()`.
2. Update `--synthetic` `TensorDataset` shape to `(n, args.in_channels, args.image_size, args.image_size)`.
3. Add `image_size: int = 32` parameter to `save_sample_grid(...)` and use `(n_samples, in_channels, image_size, image_size)` for `z0`; pass `image_size=args.image_size` at all call sites in `main()`.
4. Update `generate_reflow_pairs(..., image_shape=(args.in_channels, args.image_size, args.image_size), ...)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n torch-env pytest tests/test_train_chestmnist.py::test_train_synthetic_1ch_64x64_mps_or_cpu -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/train.py tests/test_train_chestmnist.py
git commit -m "feat: add --image-size support to train.py for 64x64 1-channel RF"
```

---

### Task 2: Install `medmnist` & Add `chestmnist` DataLoader to `scripts/train.py`

**Files:**
- Modify: `scripts/train.py:105-126` (`build_dataloader`)
- Test: `tests/test_train_chestmnist.py`

**Interfaces:**
- Consumes: `medmnist.ChestMNIST(split="train", size=args.image_size, download=True, transform=tf)`
- Produces: `build_dataloader(args, device)` supporting `args.dataset == "chestmnist"` with 1-channel `[-1, 1]` normalization

- [ ] **Step 1: Install `medmnist` in `torch-env`**

Run: `conda run -n torch-env pip install medmnist`
Verify: `conda run -n torch-env python -c "import medmnist; print(medmnist.__version__)"` prints version cleanly.

- [ ] **Step 2: Write the failing test for `chestmnist` dataloader**

Append to `tests/test_train_chestmnist.py`:
```python
import argparse
import torch
from scripts.train import build_dataloader


def test_build_dataloader_chestmnist_64() -> None:
    args = argparse.Namespace(
        synthetic=False,
        latent_path=None,
        dataset="chestmnist",
        data_dir="./data",
        in_channels=1,
        image_size=64,
        batch_size=8,
        num_workers=0,
    )
    loader = build_dataloader(args, torch.device("cpu"))
    x, y = next(iter(loader))
    assert x.shape == (8, 1, 64, 64)
    assert x.min() >= -1.0 and x.max() <= 1.0
```

- [ ] **Step 3: Run test to verify it fails**

Run: `conda run -n torch-env pytest tests/test_train_chestmnist.py::test_build_dataloader_chestmnist_64 -v`
Expected: FAIL (currently falls through to `CIFAR10` 3-channel branch and fails channel normalization or shape).

- [ ] **Step 4: Implement `chestmnist` branch in `build_dataloader` (`scripts/train.py`)**

In `scripts/train.py` (`build_dataloader`):
- When `args.dataset == "chestmnist"`:
  - Use `transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])` (or conditional on `args.in_channels == 1`).
  - Instantiate `medmnist.ChestMNIST(root=args.data_dir, split="train", size=args.image_size, download=True, transform=tf)` (lazily importing `ChestMNIST` inside the branch so non-medical runs don't require `medmnist`, and ensuring `Path(args.data_dir).mkdir(parents=True, exist_ok=True)`).
- Keep existing `svhn`, `mnist`, and `cifar10` branches unchanged.

- [ ] **Step 5: Run test to verify it passes**

Run: `conda run -n torch-env pytest tests/test_train_chestmnist.py -v`
Expected: All tests in `tests/test_train_chestmnist.py` PASS.

- [ ] **Step 6: Commit**

```bash
git add scripts/train.py tests/test_train_chestmnist.py
git commit -m "feat: add ChestMNIST 64x64 1-channel dataloader to train.py"
```

---

### Task 3: Add `configs/chestmnist_mps.yaml` & Verify MPS Training Run

**Files:**
- Create: `configs/chestmnist_mps.yaml`
- Test: `tests/test_train_chestmnist.py`

**Interfaces:**
- Consumes: `scripts/train.py --config configs/chestmnist_mps.yaml`
- Produces: `configs/chestmnist_mps.yaml`, verified MPS checkpoint + `samples_ep*.png` under `./outputs/chestmnist_mps/chestmnist`

- [ ] **Step 1: Create `configs/chestmnist_mps.yaml`**

```yaml
# Local Apple Silicon (MPS) training configuration for Unconditional 1-RF on ChestMNIST (1x64x64)
dataset: chestmnist
data_dir: ./data
out_dir: ./outputs/chestmnist_mps

device: mps
dtype: fp32
compile: false

in_channels: 1
image_size: 64
base_channels: 64
num_classes: 0
epochs: 30
batch_size: 64
lr: 2.0e-4
ema_decay: 0.999

t_sampling: logit_normal
cond_drop_prob: 0.0
cfg_scale: 1.0

num_workers: 2
log_every: 200
sample_every: 5
sample_steps: 20
seed: 42
```

- [ ] **Step 2: Run 5-step MPS verification smoke test with the config**

Run:
```bash
conda run -n torch-env python scripts/train.py --config configs/chestmnist_mps.yaml --max-steps 5 --sample-every 1 --no-plot --out-dir /tmp/chestmnist_smoke
```
Expected: Exits `0`, logs `Running on device=mps, dtype=torch.float32, compile=False, dataset=chestmnist`, prints finite loss, writes `/tmp/chestmnist_smoke/chestmnist/samples_ep001.png` and `ckpt_last.pt`.

- [ ] **Step 3: Commit**

```bash
git add configs/chestmnist_mps.yaml
git commit -m "feat: add ChestMNIST 64x64 MPS Rectified Flow training config"
```

- [ ] **Step 4: Launch full 30-epoch `ChestMNIST` 1-RF training on MPS**

Run:
```bash
conda run -n torch-env python scripts/train.py --config configs/chestmnist_mps.yaml
```
Expected: Completes 30 epochs cleanly, saves `outputs/chestmnist_mps/chestmnist/ckpt_last.pt` (EMA weights), `metrics.csv`, `loss_curve.png`, and `samples_ep030.png` showing coherent `64×64` chest radiograph generations.
