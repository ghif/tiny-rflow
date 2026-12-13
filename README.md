# tiny-rflow

**Train and explore Rectified Flow models, from 32×32 class-conditioned images to 256×256 LSUN Bedroom generation.** This PyTorch project covers 1-Rectified Flow, Reflow, Euler and Heun sampling, and runs on Apple Silicon, CUDA, CPU, or Google Cloud TPU.

<p align="center">
  <img src="images/lsun_bedroom_interp.gif" alt="Smooth interpolation between generated LSUN Bedroom images" width="320" />
</p>

*The LSUN Bedroom demo interpolates between latent noise seeds with SLERP, then decodes each sample to a 256×256 image.*

| MNIST | SVHN | CIFAR-10 |
|:---:|:---:|:---:|
| ![MNIST generated samples](images/mnist_tpu_samples_epoch20.png) | ![SVHN generated samples](images/svhn_tpu_samples_epoch30.png) | ![CIFAR-10 generated samples](images/cifar10_tpu_samples_epoch100.png) |

[Get started](#quickstart) · [Launch the visualizer](#interactive-visualizer) · [Explore the math](article.md) · [Browse the glossary](GLOSSARY.md)

## What’s inside

- **Conditional image generation:** train on SVHN, MNIST, and CIFAR-10 at `3×32×32`; use Classifier-Free Guidance and interpolate between labels in the visualizer.
- **Unconditional latent generation:** train on LSUN Bedroom images encoded to `4×32×32` Stable Diffusion VAE latents, then decode samples to `256×256`.
- **Rectified Flow methods:** compare 1-RF and 2-RF (Reflow), logit-normal or uniform timestep sampling, and deterministic Euler or Heun ODE solvers.
- **Hardware paths:** run on Apple Silicon MPS, CUDA, CPU, or TPU through `torch_tpu`, with static-shape training and optional compilation.
- **Visual tools:** inspect training curves and NFE comparisons, explore four Gradio tabs, or try the separate one-step InstaFlow text-to-image notebook.

## Quickstart

Use `torch-env` for local runs or `torch-tpu` on a TPU VM. Install the project dependencies in the selected environment:

```bash
git clone https://github.com/ghif/tiny-rflow.git
cd tiny-rflow
conda activate torch-env
pip install -r requirements.txt
```

Run a short offline smoke test (no dataset download):

```bash
python scripts/train.py --synthetic --epochs 1 --max-steps 20 --log-every 5
```

Train a dataset model on Apple Silicon:

```bash
python scripts/train.py --config configs/svhn_mps.yaml
```

The trainer downloads SVHN, MNIST, or CIFAR-10 when needed. Checkpoints, sample grids, CSV metrics, and loss curves are written under `outputs/`.

## Train and sample

Run the same training entry point with a config for your device:

```bash
# Local Apple Silicon
python scripts/train.py --config configs/mnist_mps.yaml

# CUDA GPU
python scripts/train.py --config configs/mnist_gpu.yaml

# TPU VM (activate torch-tpu and install torch_tpu first)
python scripts/train.py --config configs/svhn_tpu.yaml
```

For Colab, `scripts/run_colab_tpu.sh` launches a configured TPU or GPU run and can download its artifacts when it finishes. For a Cloud TPU VM, see `scripts/run_cloud_tpu.sh`.

Compare sampling step counts from a checkpoint:

```bash
python scripts/sample.py \
  --checkpoint outputs/svhn_mps/svhn/ckpt_1rf.pt \
  --steps 1 4 10 25 \
  --method euler \
  --cfg-scale 2.0 \
  --out outputs/svhn_nfe_comparison.png
```

To train a 2-RF model from a 1-RF checkpoint, add Reflow options:

```bash
python scripts/train.py \
  --config configs/svhn_mps.yaml \
  --reflow-from outputs/svhn_mps/svhn/ckpt_1rf.pt \
  --reflow-pairs 50000 \
  --reflow-steps 50
```

## LSUN Bedroom latent workflow

The LSUN path uses `diffusers` to encode 256×256 bedrooms into Stable Diffusion VAE latents before training. The encoder also needs `pyarrow` and `huggingface_hub`:

```bash
pip install pyarrow huggingface_hub
python scripts/prepare_lsun_latents.py \
  --out ./data/lsun_bedroom_latents_256.pt \
  --max-samples 100000
```

Then train on a TPU using the supplied config (override the latent path for your machine):

```bash
conda activate torch-tpu
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/train.py \
  --config configs/lsun_bedroom_tpu.yaml \
  --latent-path ./data/lsun_bedroom_latents_256.pt
```

The config uses the `stabilityai/sd-vae-ft-mse` decoder. Update `latent_path` and device settings in the config if your TPU data path differs.

## Interactive visualizer

Launch the four-tab Gradio app:

```bash
python scripts/app.py
```

- **MNIST, SVHN, and CIFAR-10:** adjust class-label sliders to blend class conditioning.
- **LSUN Bedroom:** use SLERP to morph between two latent noise seeds; choose the ODE solver and sampling step count.

The app prefers local checkpoints and can fetch missing checkpoints from `gs://rectified-flow/checkpoints`. On Apple Silicon it defaults to MPS. For manual checkpoint selection, use `--mnist-ckpt`, `--svhn-ckpt`, `--cifar10-ckpt`, or `--lsun-ckpt`.

## More to explore

- [Rectified Flow from first principles](article.md) — derivations, algorithms, Reflow, TorchTPU notes, and implementation details.
- [InstaFlow one-step text-to-image notebook](notebooks/instaflow_text_to_image.ipynb) — a self-contained Google Colab demo using `XCLiu/instaflow_0_9B_from_sd_1_5`.
- [Glossary](GLOSSARY.md) — 1-RF, 2-RF, NFE, CFG, SLERP, and other project terms.
- [TTA literature survey](docs/rectified_flow_tta_survey.md) — research notes on test-time adaptation with Rectified Flow.

## Project map

| Path | Purpose |
|---|---|
| `rflow/` | Rectified Flow objectives, samplers, model, device helpers, and plotting |
| `configs/` | MPS, CUDA, and TPU training configs, including LSUN Bedroom |
| `scripts/` | Training, sampling, dataset preparation, plotting, and demo entry points |
| `notebooks/` | One-step InstaFlow text-to-image Colab notebook |
| `images/` | Generated samples, training curves, and visual comparisons |
