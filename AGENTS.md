# AGENTS.md

## Python / Conda Environment

**Important:** Always use either the `torch-tpu` or `torch-env` conda environment when running Python scripts, training, sampling, or tests in this repository. Do not use the `base` environment or system Python.

- Activate one of the environments before running commands:
  ```bash
  conda activate torch-tpu
  # or
  conda activate torch-env
  ```
- Or run a single command via `conda run`:
  ```bash
  conda run -n torch-tpu python <script.py>
  # or
  conda run -n torch-env python <script.py>
  ```

Use `torch-tpu` when working with Google Cloud TPU (`torch_tpu`), and `torch-env` (or `torch-tpu` if `torch-env` is not present on the machine) for local GPU/MPS/CPU runs.

## Repository Overview

- `rflow/` — Core package (`device.py`, `flow.py`, `model.py`, `plotting.py`)
- `configs/` — YAML configs for SVHN, MNIST, and CIFAR-10 across MPS, CUDA, and TPU
- `scripts/` — All standalone entrypoints and runner scripts:
  - `scripts/train.py` — Main training & 2-RF Reflow entrypoint
  - `scripts/sample.py` — Conditional NFE comparison grid generator
  - `scripts/plot.py` — Plot training loss & throughput from `metrics.csv`
  - `scripts/app.py` — Interactive Gradio demo
  - `scripts/prepare_data.py` — Download & verify datasets
  - `scripts/run_cloud_tpu.sh`, `scripts/run_colab_tpu.sh`, `scripts/run_parallel.sh` — Cloud/Colab TPU & parallel runners
- `notebooks/` — Companion notebooks (including `instaflow_text_to_image.ipynb` for 1-step InstaFlow text-to-image on Colab)
- `GLOSSARY.md` — Domain glossary for Rectified Flow concepts
