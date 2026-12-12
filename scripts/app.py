"""Interactive 4-tab Gradio demo (MNIST, SVHN, CIFAR-10, LSUN Bedroom) with 0-1 interpolation and GCS fallback."""

import argparse
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
from PIL import Image
import torch

from rflow.device import autocast_context, get_device, get_dtype, sync_device
from rflow.flow import sample_ode
from rflow.model import TimeUNet

GCS_CHECKPOINTS_ROOT = "gs://rectified-flow/checkpoints"

DATASET_SPECS: dict[str, dict[str, object]] = {
    "mnist": {
        "tab_title": "MNIST visualization",
        "display_name": "MNIST",
        "conditional": True,
        "labels": [str(i) for i in range(10)],
        "gcs_fallbacks": [
            f"{GCS_CHECKPOINTS_ROOT}/mnist_tpu/mnist/ckpt_2rf.pt",
            f"{GCS_CHECKPOINTS_ROOT}/mnist_tpu/mnist/ckpt_1rf.pt",
        ],
    },
    "svhn": {
        "tab_title": "SVHN visualization",
        "display_name": "SVHN",
        "conditional": True,
        "labels": [str(i) for i in range(10)],
        "gcs_fallbacks": [
            f"{GCS_CHECKPOINTS_ROOT}/svhn_tpu/svhn/ckpt_2rf.pt",
            f"{GCS_CHECKPOINTS_ROOT}/svhn_tpu/svhn/ckpt_1rf.pt",
        ],
    },
    "cifar10": {
        "tab_title": "CIFAR-10 visualization",
        "display_name": "CIFAR-10",
        "conditional": True,
        "labels": [
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ],
        "gcs_fallbacks": [
            f"{GCS_CHECKPOINTS_ROOT}/cifar10_tpu_2rf/cifar10/ckpt_2rf.pt",
            f"{GCS_CHECKPOINTS_ROOT}/cifar10_tpu/cifar10/ckpt_1rf.pt",
        ],
    },
    "lsun_bedroom": {
        "tab_title": "LSUN Bedroom visualization",
        "display_name": "LSUN Bedroom",
        "conditional": False,
        "labels": [],
        "gcs_fallbacks": [
            f"{GCS_CHECKPOINTS_ROOT}/lsun_bedroom_tpu_2rf/lsun_bedroom/ckpt_2rf.pt",
            f"{GCS_CHECKPOINTS_ROOT}/lsun_bedroom_tpu/lsun_bedroom/ckpt_1rf.pt",
        ],
    },
}


def _default_device() -> str:
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "auto"


def _find_local_checkpoint(dataset: str, outputs_dir: Path) -> Path | None:
    """Find the best local checkpoint for `dataset` under `outputs_dir`, preferring ckpt_2rf.pt."""
    if not outputs_dir.exists():
        return None

    for ckpt_name in ("ckpt_2rf.pt", "ckpt_1rf.pt"):
        matches = sorted(
            [
                p
                for p in outputs_dir.rglob(ckpt_name)
                if "gcs_cache" not in p.parts and dataset in p.parts
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            return matches[0]

    cache_dir = outputs_dir / "gcs_cache" / dataset
    for ckpt_name in ("ckpt_2rf.pt", "ckpt_1rf.pt"):
        cached = cache_dir / ckpt_name
        if cached.exists():
            return cached

    return None


def _run_gcs_command(args_gcloud: list[str], args_gsutil: list[str]) -> str:
    """Run a GCS CLI command using `gcloud storage` with `gsutil` fallback."""
    if shutil.which("gcloud"):
        res = subprocess.run(args_gcloud, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            return res.stdout
    if shutil.which("gsutil"):
        res = subprocess.run(args_gsutil, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            return res.stdout
    raise RuntimeError(
        "Failed to access GCS bucket. Ensure `gcloud` or `gsutil` is installed and authenticated."
    )


def _find_gcs_checkpoint_uri(dataset: str) -> str:
    """Locate the best checkpoint URI for `dataset` in gs://rectified-flow/checkpoints."""
    pattern = f"{GCS_CHECKPOINTS_ROOT}/**/{dataset}/ckpt_*.pt"
    try:
        out = _run_gcs_command(
            ["gcloud", "storage", "ls", pattern],
            ["gsutil", "ls", pattern],
        )
        uris = [line.strip() for line in out.splitlines() if line.strip().endswith(".pt")]
        for ckpt_name in ("ckpt_2rf.pt", "ckpt_1rf.pt"):
            preferred = [u for u in uris if u.endswith(f"/{ckpt_name}")]
            if preferred:
                return sorted(preferred)[-1]
    except RuntimeError:
        pass

    fallbacks = list(DATASET_SPECS[dataset]["gcs_fallbacks"])  # type: ignore[arg-type]
    for uri in fallbacks:
        try:
            _run_gcs_command(
                ["gcloud", "storage", "ls", uri],
                ["gsutil", "ls", uri],
            )
            return uri
        except RuntimeError:
            continue

    raise FileNotFoundError(
        f"No checkpoint found for '{dataset}' locally under ./outputs or in {GCS_CHECKPOINTS_ROOT}."
    )


def resolve_checkpoint(
    dataset: str,
    explicit_path: str | None = None,
    outputs_dir: Path = ROOT / "outputs",
) -> Tuple[Path, str]:
    """Resolve a checkpoint locally or download from gs://rectified-flow/checkpoints into gcs_cache."""
    if explicit_path:
        ckpt_file = Path(explicit_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Explicit checkpoint not found: {ckpt_file}")
        return ckpt_file, f"explicit ({ckpt_file})"

    local_ckpt = _find_local_checkpoint(dataset, outputs_dir)
    if local_ckpt is not None:
        source = "gcs_cache" if "gcs_cache" in local_ckpt.parts else "local"
        return local_ckpt, f"{source} ({local_ckpt})"

    uri = _find_gcs_checkpoint_uri(dataset)
    cache_dir = outputs_dir / "gcs_cache" / dataset
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / Path(uri).name
    print(f"[{dataset}] Local checkpoint not found. Downloading {uri} -> {dest} ...", flush=True)
    _run_gcs_command(
        ["gcloud", "storage", "cp", uri, str(dest)],
        ["gsutil", "cp", uri, str(dest)],
    )
    return dest, f"gcs -> {dest}"


def load_sampler_model(
    checkpoint_path: Path, device_str: str = "auto", dtype_str: str = "auto"
) -> Tuple[TimeUNet, Any, torch.device, torch.dtype, int, int, int | str]:
    """Load a trained TimeUNet EMA checkpoint (and optional SD VAE decoder) for inference."""
    device = get_device(device_str)
    dtype = get_dtype(dtype_str, device)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", {})
    in_channels = ckpt_args.get("in_channels", 3)
    base_channels = ckpt_args.get("base_channels", 64)
    num_classes = ckpt_args.get("num_classes", 10)
    vae_id = ckpt_args.get("vae_id", None)
    epoch = ckpt.get("epoch", "?")

    model = TimeUNet(
        in_channels=in_channels, base_channels=base_channels, num_classes=num_classes
    ).to(device=device)
    model.load_state_dict(ckpt["ema_state_dict"])
    if device.type == "tpu" and dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)
    model.eval()

    vae = None
    if vae_id:
        from diffusers import AutoencoderKL

        print(f"Loading VAE decoder '{vae_id}' on device={device}...", flush=True)
        vae = AutoencoderKL.from_pretrained(vae_id, torch_dtype=torch.float32).to(device=device)
        vae.eval()

    return model, vae, device, dtype, in_channels, num_classes, epoch


def tensor_to_pil(img_tensor: torch.Tensor, display_size: int = 256) -> Image.Image:
    """Convert a (1, 3, H, W) tensor in [-1, 1] to a crisp PIL image."""
    img = ((img_tensor[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
    arr = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    if display_size and display_size != pil_img.width:
        resample = Image.Resampling.BILINEAR if pil_img.width >= 128 else Image.Resampling.NEAREST
        pil_img = pil_img.resize((display_size, display_size), resample)
    return pil_img


def slerp(z0_a: torch.Tensor, z0_b: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two noise tensors, preserving Gaussian norm."""
    if alpha <= 0.0:
        return z0_a
    if alpha >= 1.0:
        return z0_b

    a_flat = z0_a.flatten()
    b_flat = z0_b.flatten()
    a_norm = a_flat / a_flat.norm().clamp_min(1e-8)
    b_norm = b_flat / b_flat.norm().clamp_min(1e-8)
    dot = torch.clamp((a_norm * b_norm).sum(), -0.9999, 0.9999)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if sin_omega.abs() < 1e-6:
        return (1.0 - alpha) * z0_a + alpha * z0_b
    w_a = torch.sin((1.0 - alpha) * omega) / sin_omega
    w_b = torch.sin(alpha * omega) / sin_omega
    return w_a * z0_a + w_b * z0_b


def format_blend_summary(weights: list[float], labels: list[str]) -> str:
    """Format normalized active class weights for the UI status box."""
    total = sum(max(0.0, float(w)) for w in weights)
    if total <= 0.0:
        return "unconditional (null_class)"
    active = [
        f"{labels[i]}={max(0.0, float(w)) / total:.2f}"
        for i, w in enumerate(weights)
        if float(w) > 0.0
    ]
    return ", ".join(active)


class RectifiedFlowSampler:
    """Stateful wrapper around a loaded Rectified Flow model (pixel or latent space)."""

    def __init__(
        self,
        dataset: str,
        checkpoint_path: Path,
        source_label: str,
        device_str: str = "auto",
        dtype_str: str = "auto",
    ) -> None:
        self.dataset = dataset
        self.checkpoint_path = checkpoint_path
        self.source_label = source_label
        self._lock = threading.Lock()
        (
            self.model,
            self.vae,
            self.device,
            self.dtype,
            self.in_channels,
            self.num_classes,
            self.epoch,
        ) = load_sampler_model(checkpoint_path, device_str=device_str, dtype_str=dtype_str)

    def _decode_if_latent(self, samples: torch.Tensor) -> torch.Tensor:
        if self.vae is None:
            return samples
        with torch.no_grad():
            scaling = float(getattr(self.vae.config, "scaling_factor", 0.18215))
            return self.vae.decode(samples.float() / scaling, return_dict=False)[0]

    def generate(
        self,
        label_weights: list[float],
        steps: int,
        cfg_scale: float,
        method: str,
        seed: int,
    ) -> Tuple[Image.Image, str]:
        """Generate a single image conditioned on interpolated 0-1 label weights."""
        n_steps = int(max(1, steps))
        seed_val = int(seed)
        clamped = [max(0.0, min(1.0, float(w))) for w in label_weights[: self.num_classes]]
        if len(clamped) < self.num_classes:
            clamped.extend([0.0] * (self.num_classes - len(clamped)))

        with self._lock:
            gen = torch.Generator(device="cpu").manual_seed(seed_val)
            z0 = torch.randn(1, self.in_channels, 32, 32, generator=gen).to(
                device=self.device,
                dtype=self.dtype if self.device.type == "tpu" else torch.float32,
            )
            y_weights = torch.tensor([clamped], device=self.device, dtype=torch.float32)

            sync_device(self.device)
            t0 = time.perf_counter()
            with autocast_context(self.device, self.dtype):
                latents_or_imgs = sample_ode(
                    self.model,
                    z0,
                    y=y_weights,
                    steps=n_steps,
                    method=method,
                    cfg_scale=float(cfg_scale),
                    null_class=self.num_classes,
                )
                imgs = self._decode_if_latent(latents_or_imgs)
            sync_device(self.device)
            dt = time.perf_counter() - t0

        pil_img = tensor_to_pil(imgs)
        labels = list(DATASET_SPECS[self.dataset]["labels"])  # type: ignore[arg-type]
        blend = format_blend_summary(clamped, labels)
        status = (
            f"dataset={self.dataset} | blend=[{blend}] | steps={n_steps} | method={method} | "
            f"cfg={float(cfg_scale):.1f} | seed={seed_val} | time={dt:.3f}s | "
            f"device={self.device.type} | epoch={self.epoch} | ckpt={self.source_label}"
        )
        return pil_img, status

    def generate_unconditional(
        self,
        seed_a: int,
        seed_b: int,
        alpha: float,
        steps: int,
        method: str,
    ) -> Tuple[Image.Image, str]:
        """Generate an unconditional image by SLERP-interpolating between two noise seeds."""
        n_steps = int(max(1, steps))
        alpha_val = max(0.0, min(1.0, float(alpha)))
        seed_a_val = int(seed_a)
        seed_b_val = int(seed_b)

        with self._lock:
            gen_a = torch.Generator(device="cpu").manual_seed(seed_a_val)
            gen_b = torch.Generator(device="cpu").manual_seed(seed_b_val)
            z0_a = torch.randn(1, self.in_channels, 32, 32, generator=gen_a)
            z0_b = torch.randn(1, self.in_channels, 32, 32, generator=gen_b)
            z0 = slerp(z0_a, z0_b, alpha_val).to(
                device=self.device,
                dtype=self.dtype if self.device.type == "tpu" else torch.float32,
            )

            sync_device(self.device)
            t0 = time.perf_counter()
            with autocast_context(self.device, self.dtype):
                latents_or_imgs = sample_ode(
                    self.model,
                    z0,
                    y=None,
                    steps=n_steps,
                    method=method,
                    cfg_scale=1.0,
                    null_class=0,
                )
                imgs = self._decode_if_latent(latents_or_imgs)
            sync_device(self.device)
            dt = time.perf_counter() - t0

        pil_img = tensor_to_pil(imgs, display_size=320)
        status = (
            f"dataset={self.dataset} | slerp(alpha={alpha_val:.2f}, seedA={seed_a_val}, seedB={seed_b_val}) | "
            f"steps={n_steps} | method={method} | time={dt:.3f}s | "
            f"device={self.device.type} | epoch={self.epoch} | ckpt={self.source_label}"
        )
        return pil_img, status


class ModelRegistry:
    """Lazy, thread-safe per-dataset checkpoint resolver and sampler cache."""

    def __init__(
        self,
        explicit_ckpts: dict[str, str | None],
        device_str: str = "auto",
        dtype_str: str = "auto",
        outputs_dir: Path = ROOT / "outputs",
    ) -> None:
        self.explicit_ckpts = explicit_ckpts
        self.device_str = device_str
        self.dtype_str = dtype_str
        self.outputs_dir = outputs_dir
        self._samplers: dict[str, RectifiedFlowSampler] = {}
        self._lock = threading.Lock()

    def get(self, dataset: str) -> RectifiedFlowSampler:
        with self._lock:
            if dataset not in self._samplers:
                ckpt_path, source_label = resolve_checkpoint(
                    dataset,
                    explicit_path=self.explicit_ckpts.get(dataset),
                    outputs_dir=self.outputs_dir,
                )
                self._samplers[dataset] = RectifiedFlowSampler(
                    dataset=dataset,
                    checkpoint_path=ckpt_path,
                    source_label=source_label,
                    device_str=self.device_str,
                    dtype_str=self.dtype_str,
                )
            return self._samplers[dataset]


def _build_conditional_tab(dataset: str, registry: ModelRegistry) -> None:
    """Construct one conditional dataset tab with 10 0-1 label interpolation sliders."""
    spec = DATASET_SPECS[dataset]
    labels: list[str] = list(spec["labels"])  # type: ignore[arg-type]
    display_name = str(spec["display_name"])

    def _generate(steps: int, cfg_scale: float, method: str, seed: int, *slider_vals: float):
        try:
            sampler = registry.get(dataset)
            return sampler.generate(list(slider_vals), steps, cfg_scale, method, seed)
        except Exception as exc:
            return None, f"Error loading/generating {display_name}: {exc}"

    def _randomize_noise(steps: int, cfg_scale: float, method: str, *slider_vals: float):
        new_seed = random.randint(0, 2**31 - 1)
        img, status = _generate(steps, cfg_scale, method, new_seed, *slider_vals)
        return new_seed, img, status

    def _reset_sliders(steps: int, cfg_scale: float, method: str, seed: int):
        defaults = [1.0] + [0.0] * (len(labels) - 1)
        img, status = _generate(steps, cfg_scale, method, seed, *defaults)
        return (*defaults, img, status)

    gr.Markdown(
        f"### {display_name} Label Interpolation\n"
        "Adjust any combination of label sliders (`0.0–1.0`) to interpolate between class embeddings "
        "(weights are normalized automatically; all `0.0` falls back to unconditional generation)."
    )

    with gr.Row():
        with gr.Column(scale=3):
            sliders: list[gr.Slider] = []
            for row_start in range(0, len(labels), 2):
                with gr.Row():
                    for idx in range(row_start, min(row_start + 2, len(labels))):
                        sliders.append(
                            gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                step=0.05,
                                value=(1.0 if idx == 0 else 0.0),
                                label=f"Class {idx}: {labels[idx]}",
                            )
                        )

            with gr.Row():
                steps = gr.Slider(minimum=1, maximum=50, step=1, value=20, label="Sampling Steps (NFE)")
                cfg_scale = gr.Slider(minimum=1.0, maximum=5.0, step=0.1, value=2.0, label="CFG Scale")

            with gr.Row():
                method = gr.Radio(choices=["euler", "heun"], value="euler", label="ODE Solver")
                seed = gr.Number(value=42, precision=0, label="Noise Seed")

            with gr.Row():
                reset_btn = gr.Button("Reset Sliders", variant="secondary")
                randomize_btn = gr.Button("Randomize Noise", variant="secondary")
                generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column(scale=2):
            output_image = gr.Image(
                label=f"Generated {display_name} Image (32×32 upscaled)",
                type="pil",
                height=320,
                width=320,
            )
            status = gr.Textbox(
                label="Sampling & Checkpoint Info",
                value=f"Ready — click Generate (or adjust a slider) to load {display_name}.",
                interactive=False,
                lines=3,
            )

    all_inputs = [steps, cfg_scale, method, seed, *sliders]
    for comp in (steps, cfg_scale, method, seed, *sliders):
        comp.input(fn=_generate, inputs=all_inputs, outputs=[output_image, status])

    generate_btn.click(fn=_generate, inputs=all_inputs, outputs=[output_image, status])
    randomize_btn.click(
        fn=_randomize_noise,
        inputs=[steps, cfg_scale, method, *sliders],
        outputs=[seed, output_image, status],
    )
    reset_btn.click(
        fn=_reset_sliders,
        inputs=[steps, cfg_scale, method, seed],
        outputs=[*sliders, output_image, status],
    )


def _build_unconditional_tab(dataset: str, registry: ModelRegistry) -> None:
    """Construct the LSUN Bedroom unconditional latent-space tab with 0-1 SLERP noise interpolation."""
    spec = DATASET_SPECS[dataset]
    display_name = str(spec["display_name"])

    def _generate(seed_a: int, seed_b: int, alpha: float, steps: int, method: str):
        try:
            sampler = registry.get(dataset)
            return sampler.generate_unconditional(seed_a, seed_b, alpha, steps, method)
        except Exception as exc:
            return None, f"Error loading/generating {display_name}: {exc}"

    def _randomize_seeds(alpha: float, steps: int, method: str):
        new_a = random.randint(0, 2**31 - 1)
        new_b = random.randint(0, 2**31 - 1)
        img, status = _generate(new_a, new_b, alpha, steps, method)
        return new_a, new_b, img, status

    def _reset_alpha(seed_a: int, seed_b: int, steps: int, method: str):
        img, status = _generate(seed_a, seed_b, 0.0, steps, method)
        return 0.0, img, status

    gr.Markdown(
        f"### {display_name} Latent Noise Interpolation (256×256)\n"
        "The `lsun_bedroom` model is an unconditional latent Rectified Flow (`4×32×32` decoded via `stabilityai/sd-vae-ft-mse`). "
        "Use the `0.0–1.0` **Noise Interpolation (SLERP)** slider to morph smoothly between **Seed A** (`0.0`) and **Seed B** (`1.0`)."
    )

    with gr.Row():
        with gr.Column(scale=3):
            alpha = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=0.0,
                label="Noise Interpolation α (0.0 = Seed A, 1.0 = Seed B)",
            )
            with gr.Row():
                seed_a = gr.Number(value=42, precision=0, label="Seed A (α = 0.0)")
                seed_b = gr.Number(value=123, precision=0, label="Seed B (α = 1.0)")

            with gr.Row():
                steps = gr.Slider(minimum=1, maximum=50, step=1, value=25, label="Sampling Steps (NFE)")
                method = gr.Radio(choices=["euler", "heun"], value="euler", label="ODE Solver")

            with gr.Row():
                reset_btn = gr.Button("Reset α = 0", variant="secondary")
                randomize_btn = gr.Button("Randomize Seeds", variant="secondary")
                generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column(scale=2):
            output_image = gr.Image(
                label=f"Generated {display_name} Image (256×256)",
                type="pil",
                height=320,
                width=320,
            )
            status = gr.Textbox(
                label="Sampling & Checkpoint Info",
                value=f"Ready — click Generate (or drag α) to load {display_name} + SD VAE.",
                interactive=False,
                lines=3,
            )

    all_inputs = [seed_a, seed_b, alpha, steps, method]
    for comp in all_inputs:
        comp.input(fn=_generate, inputs=all_inputs, outputs=[output_image, status])

    generate_btn.click(fn=_generate, inputs=all_inputs, outputs=[output_image, status])
    randomize_btn.click(
        fn=_randomize_seeds,
        inputs=[alpha, steps, method],
        outputs=[seed_a, seed_b, output_image, status],
    )
    reset_btn.click(
        fn=_reset_alpha,
        inputs=[seed_a, seed_b, steps, method],
        outputs=[alpha, output_image, status],
    )


def build_ui(registry: ModelRegistry) -> gr.Blocks:
    """Construct the 4-tab Gradio Blocks interface."""
    with gr.Blocks(title="Conditional & Latent Rectified Flow — Multi-Dataset Visualizer") as demo:
        gr.Markdown(
            "# Rectified Flow Visualizer\n"
            "Explore **MNIST**, **SVHN**, **CIFAR-10** (`0–1` label interpolation) and **LSUN Bedroom** (`0–1` SLERP latent noise interpolation). "
            "Missing local checkpoints are fetched automatically from `gs://rectified-flow/checkpoints`."
        )
        with gr.Tabs():
            for dataset in ("mnist", "svhn", "cifar10", "lsun_bedroom"):
                with gr.Tab(str(DATASET_SPECS[dataset]["tab_title"])):
                    if DATASET_SPECS[dataset]["conditional"]:
                        _build_conditional_tab(dataset, registry)
                    else:
                        _build_unconditional_tab(dataset, registry)

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4-tab Gradio UI for Rectified Flow")
    p.add_argument("--mnist-ckpt", type=str, default=None, help="Optional explicit MNIST checkpoint path")
    p.add_argument("--svhn-ckpt", type=str, default=None, help="Optional explicit SVHN checkpoint path")
    p.add_argument("--cifar10-ckpt", type=str, default=None, help="Optional explicit CIFAR-10 checkpoint path")
    p.add_argument("--lsun-ckpt", type=str, default=None, help="Optional explicit LSUN Bedroom checkpoint path")
    p.add_argument("--device", type=str, default=_default_device(), help="mps | auto | tpu | cuda | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | bf16 | fp32")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    registry = ModelRegistry(
        explicit_ckpts={
            "mnist": args.mnist_ckpt,
            "svhn": args.svhn_ckpt,
            "cifar10": args.cifar10_ckpt,
            "lsun_bedroom": args.lsun_ckpt,
        },
        device_str=args.device,
        dtype_str=args.dtype,
    )
    demo = build_ui(registry)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
