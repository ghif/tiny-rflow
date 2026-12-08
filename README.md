# tiny-rflow

A minimal, from-scratch PyTorch implementation of **Conditional Rectified Flow** (`1-RF` and `2-RF` Reflow) for `3×32×32` visual generation (SVHN, MNIST, CIFAR-10), designed to run seamlessly across **Apple Silicon (MPS)**, **CUDA GPUs**, **CPU**, and **Google Cloud TPUs via TorchTPU (`torch_tpu`)**.

<p align="center">
  <img src="images/svhn_mps_samples_epoch30.png" alt="SVHN Conditional Samples (Epoch 30)" width="48%" />
  <img src="images/svhn_mps_nfe.gif" alt="SVHN NFE Sampling Progression" width="48%" />
</p>

---

## Features

- **From-scratch Conditional Rectified Flow (`rflow/flow.py`):**
  - Straight-line linear interpolation $X_t = (1 - t) X_0 + t X_1$ with velocity regression target $v^* = X_1 - X_0$.
  - Logit-normal ($t = \sigma(\mathcal{N}(0, 1))$) and uniform timestep sampling.
  - Classifier-Free Guidance (CFG) with label dropout during training and batched conditional/unconditional extrapolation at inference.
  - Deterministic **Euler** and **Heun** (2nd-order) ODE integrators.
  - **2-Rectified Flow (Reflow)** coupling generation (`--reflow-from`) to straighten ODE trajectories for few-step and 1-step sampling.
- **Compact Static-Shape U-Net (`rflow/model.py`):**
  - 3-stage `TimeUNet` (`32×32 → 16×16 → 8×8`) with GroupNorm, SiLU scale-shift time+label conditioning, and 8×8 multi-head self-attention.
- **Unified Multi-Backend Execution (`rflow/device.py`):**
  - Automatic or explicit device selection: `tpu` (`torch_tpu`), `cuda`, `mps`, or `cpu`.
  - Static batch shapes (`drop_last=True`), `bfloat16` autocast on TPU/CUDA, `torch.compile(..., backend="tpu")` support, vectorized `_foreach_` EMA updates, and persistent DataLoader workers.
- **Domain-Adaptation-Ready Datasets:**
  - Supports **SVHN**, **CIFAR-10**, and **MNIST** (resized & 3-channel grayscaled to `3×32×32` to match SVHN dimensionality).
- **Logging, Plotting & Interactive Demo:**
  - Periodic terminal step/epoch logging, CSV metric logs (`metrics.csv`, `step_metrics.csv`), automatic `matplotlib` loss/throughput plots (`plot.py`), NFE comparison grids (`sample.py`), and a Gradio web UI (`app.py`).

---

## Architecture & Visual Results

<p align="center">
  <img src="images/time_unet.png" alt="TimeUNet Architecture" width="85%" />
</p>

| SVHN Training (`configs/svhn_mps.yaml`) | MNIST Training (`configs/mnist_mps.yaml`) |
|---|---|
| ![SVHN Loss Curve](images/svhn_mps_loss.png) | ![MNIST Loss Curve](images/mnist_mps_loss.png) |
| ![SVHN Epoch Progression](images/svhn_mps_epochs.gif) | ![MNIST NFE Progression](images/mnist_mps_nfe.gif) |

For the mathematical derivations, Reflow theory, and TorchTPU notes, see [article.md](article.md) and [docs/rectified_flow_tta_survey.md](docs/rectified_flow_tta_survey.md).

---

## Repository Structure

```text
tiny-rflow/
├── rflow/
│   ├── __init__.py
│   ├── device.py          # Unified CPU / MPS / CUDA / TorchTPU device, dtype & compile helpers
│   ├── flow.py            # Rectified Flow loss, CFG velocity, Euler/Heun ODE & Reflow pairs
│   └── model.py           # Compact static-shape TimeUNet (3x32x32)
├── configs/
│   ├── svhn_mps.yaml      # SVHN on local Apple Silicon MPS (fp32)
│   ├── svhn_tpu.yaml      # SVHN on Google Cloud / Colab TPU (bf16 + torch.compile)
│   ├── mnist_mps.yaml     # MNIST (3x32x32) on local Apple Silicon MPS (fp32)
│   ├── mnist_tpu.yaml     # MNIST (3x32x32) on Google Cloud / Colab TPU (bf16 + torch.compile)
│   ├── mnist_gpu.yaml     # MNIST (3x32x32) on Colab / CUDA GPU (bf16)
│   ├── cifar10_mps.yaml   # CIFAR-10 on local Apple Silicon MPS (fp32)
│   └── cifar10_tpu.yaml   # CIFAR-10 on Google Cloud / Colab TPU (bf16 + torch.compile)
├── scripts/
│   ├── prepare_data.py    # Download & verify SVHN or MNIST datasets
│   ├── run_cloud_tpu.sh   # Run SVHN & MNIST training + sampling on a Cloud TPU VM
│   ├── run_colab_tpu.sh   # Run training on Colab TPU/GPU via `colab` CLI & download artefacts on finish
│   └── run_parallel.sh    # Launch Colab TPU in background + local MPS in foreground
├── train.py               # Main training & 2-RF Reflow entrypoint
├── sample.py              # Conditional NFE comparison grid generator
├── plot.py                # Plot training loss & throughput from metrics.csv
├── app.py                 # Interactive Gradio digit generation app
├── article.md             # Deep-dive article on Rectified Flow & TorchTPU
├── docs/                  # Literature & research notes
├── images/                # Figures, training curves & animations
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/ghif/tiny-rflow.git
cd tiny-rflow
pip install -r requirements.txt
```

Optional extras:
- **Gradio demo (`app.py`):** `pip install gradio`
- **Google Cloud TPU (`torch_tpu`):**
  ```bash
  pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
  ```

---

## Quickstart

### 1. Prepare Datasets

Download and verify SVHN, MNIST (transformed to `3×32×32`), or CIFAR-10 into your data directory:

```bash
python train.py --help  # or pre-download with scripts/prepare_data.py:
python scripts/prepare_data.py --dataset svhn --data-dir ./data
python scripts/prepare_data.py --dataset mnist --data-dir ./data
python scripts/prepare_data.py --dataset cifar10 --data-dir ./data
```

### 2. Train Locally (Apple Silicon MPS / CUDA / CPU)

```bash
# SVHN on MPS
python train.py --config configs/svhn_mps.yaml

# MNIST (3x32x32) on MPS
python train.py --config configs/mnist_mps.yaml

# CIFAR-10 on MPS
python train.py --config configs/cifar10_mps.yaml
```

Training prints step/epoch progress, saves checkpoints (`ckpt_1rf.pt`), sample grids (`samples_epoch_*.png`), CSV logs (`metrics.csv`, `step_metrics.csv`), and `loss_curve.png` under `outputs/`.

### 3. Train on Google Colab (TPU or GPU via `colab` CLI)

```bash
# Run SVHN on Colab TPU (v5e1) in background and download all artefacts on completion
bash scripts/run_colab_tpu.sh --bg

# Run MNIST on Colab TPU
COLAB_CONFIG=configs/mnist_tpu.yaml COLAB_SESSION=rflow-mnist-tpu bash scripts/run_colab_tpu.sh --bg

# Run CIFAR-10 on Colab TPU
COLAB_CONFIG=configs/cifar10_tpu.yaml COLAB_SESSION=rflow-cifar10-tpu bash scripts/run_colab_tpu.sh --bg

# Run MNIST on Colab GPU (e.g., L4 or T4)
COLAB_GPU=L4 COLAB_CONFIG=configs/mnist_gpu.yaml COLAB_SESSION=rflow-mnist-l4 bash scripts/run_colab_tpu.sh --bg
```

To run Colab TPU in the background while running local MPS in the foreground:

```bash
bash scripts/run_parallel.sh
```

### 3b. Train SVHN & MNIST on Google Cloud TPU VM

On a GCP Cloud TPU VM (`v5e1` / `v6e1`), run both SVHN and MNIST training followed by NFE comparison sampling:

```bash
# Run in foreground
bash scripts/run_cloud_tpu.sh

# Or run detached in background (logs to logs/cloud_tpu.log)
bash scripts/run_cloud_tpu.sh --bg
```

### 4. Sample & Compare NFE Steps

```bash
python sample.py \
  --checkpoint outputs/svhn_mps/svhn/ckpt_1rf.pt \
  --device auto \
  --dtype fp32 \
  --method euler \
  --steps 1 4 10 25 50 \
  --cfg-scale 2.0 \
  --out outputs/svhn_mps/svhn/nfe_comparison.png
```

### 5. Re-plot Training Curves

```bash
python plot.py --metrics outputs/svhn_mps/svhn/metrics.csv
```

### 6. 2-Rectified Flow (Reflow) *(Optional)*

Optionally straighten a trained 1-RF model's trajectories for 1–4 step sampling by generating coupled $(X_0, \hat{X}_1, y)$ pairs and fine-tuning into a 2-RF model (Stage 1 `1-RF` alone already samples well in 4–10 steps):

```bash
python train.py \
  --config configs/svhn_mps.yaml \
  --reflow-from outputs/svhn_mps/svhn/ckpt_1rf.pt \
  --reflow-pairs 50000 \
  --reflow-steps 50
```

### 7. Interactive Gradio Demo

```bash
python app.py --checkpoint outputs/svhn_mps/svhn/ckpt_1rf.pt
```
