"""Gradio demo app for conditional SVHN image generation with Rectified Flow."""

import argparse
from pathlib import Path
import random
import threading
import time
from typing import Tuple

import gradio as gr
import numpy as np
from PIL import Image
import torch

from rflow.device import autocast_context, get_device, get_dtype, sync_device
from rflow.flow import sample_ode
from rflow.model import TimeUNet

DEFAULT_CHECKPOINT = "outputs/svhn_mps/svhn/ckpt_1rf.pt"


def load_sampler_model(
    checkpoint_path: str, device_str: str = "auto", dtype_str: str = "fp32"
) -> Tuple[TimeUNet, torch.device, torch.dtype, int, int | str]:
    """Load a trained TimeUNet EMA checkpoint for inference."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    device = get_device(device_str)
    dtype = get_dtype(dtype_str)

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", {})
    base_channels = ckpt_args.get("base_channels", 64)
    num_classes = ckpt_args.get("num_classes", 10)
    epoch = ckpt.get("epoch", "?")

    model = TimeUNet(
        in_channels=3, base_channels=base_channels, num_classes=num_classes
    ).to(device=device)
    model.load_state_dict(ckpt["ema_state_dict"])
    if device.type == "tpu" and dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)
    model.eval()
    return model, device, dtype, num_classes, epoch


def tensor_to_pil(img_tensor: torch.Tensor, display_size: int = 256) -> Image.Image:
    """Convert a (1, 3, H, W) tensor in [-1, 1] to a crisp upscaled PIL image."""
    img = ((img_tensor[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
    arr = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    if display_size and display_size != pil_img.width:
        pil_img = pil_img.resize((display_size, display_size), Image.Resampling.NEAREST)
    return pil_img


class SVHNSampler:
    """Stateful wrapper around a loaded Rectified Flow model for Gradio callbacks."""

    def __init__(self, checkpoint_path: str, device_str: str = "auto", dtype_str: str = "fp32") -> None:
        self.checkpoint_path = checkpoint_path
        self._lock = threading.Lock()
        self.model, self.device, self.dtype, self.num_classes, self.epoch = load_sampler_model(
            checkpoint_path, device_str=device_str, dtype_str=dtype_str
        )

    def generate(
        self, digit: int, steps: int, cfg_scale: float, method: str, seed: int
    ) -> Tuple[Image.Image, str]:
        """Generate a single conditional SVHN image for the given parameters."""
        digit_idx = int(max(0, min(self.num_classes - 1, digit)))
        n_steps = int(max(1, steps))
        seed_val = int(seed)

        with self._lock:
            gen = torch.Generator(device="cpu").manual_seed(seed_val)
            z0 = torch.randn(1, 3, 32, 32, generator=gen).to(
                device=self.device,
                dtype=self.dtype if self.device.type == "tpu" else torch.float32,
            )
            y = torch.tensor([digit_idx], device=self.device, dtype=torch.long)

            sync_device(self.device)
            t0 = time.perf_counter()
            with autocast_context(self.device, self.dtype):
                imgs = sample_ode(
                    self.model,
                    z0,
                    y=y,
                    steps=n_steps,
                    method=method,
                    cfg_scale=float(cfg_scale),
                    null_class=self.num_classes,
                )
            sync_device(self.device)
            dt = time.perf_counter() - t0

        pil_img = tensor_to_pil(imgs)
        status = (
            f"digit={digit_idx} | steps={n_steps} | method={method} | "
            f"cfg={float(cfg_scale):.1f} | seed={seed_val} | time={dt:.3f}s | "
            f"device={self.device.type} | ckpt_epoch={self.epoch}"
        )
        return pil_img, status

    def init_random(
        self, steps: int, cfg_scale: float, method: str
    ) -> Tuple[int, int, Image.Image, str]:
        """Generate an initial random digit image on app load."""
        digit = random.randint(0, self.num_classes - 1)
        seed = random.randint(0, 2**31 - 1)
        img, status = self.generate(digit, steps, cfg_scale, method, seed)
        return digit, seed, img, status

    def randomize_noise(
        self, digit: int, steps: int, cfg_scale: float, method: str
    ) -> Tuple[int, Image.Image, str]:
        """Sample a new random noise seed and regenerate with current settings."""
        seed = random.randint(0, 2**31 - 1)
        img, status = self.generate(digit, steps, cfg_scale, method, seed)
        return seed, img, status


def build_ui(sampler: SVHNSampler) -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    with gr.Blocks(title="Conditional SVHN Rectified Flow") as demo:
        gr.Markdown(
            "# Conditional SVHN Image Generation (Rectified Flow)\n"
            "Move the **Digit Class** slider to condition the same initial noise `z0` "
            "on different digits (`0–9`), or adjust **Sampling Steps** and **CFG Scale**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                digit = gr.Slider(
                    minimum=0,
                    maximum=sampler.num_classes - 1,
                    step=1,
                    value=0,
                    label="Digit Class (0–9)",
                )
                steps = gr.Slider(
                    minimum=1,
                    maximum=50,
                    step=1,
                    value=20,
                    label="Sampling Steps (NFE)",
                )
                cfg_scale = gr.Slider(
                    minimum=1.0,
                    maximum=5.0,
                    step=0.1,
                    value=2.0,
                    label="CFG Scale",
                )
                method = gr.Radio(
                    choices=["euler", "heun"],
                    value="euler",
                    label="ODE Solver",
                )
                seed = gr.Number(
                    value=42,
                    precision=0,
                    label="Noise Seed",
                )
                with gr.Row():
                    randomize_btn = gr.Button("Randomize Noise", variant="secondary")
                    generate_btn = gr.Button("Generate", variant="primary")

            with gr.Column(scale=1):
                output_image = gr.Image(
                    label="Generated SVHN Image (32×32 upscaled)",
                    type="pil",
                    height=320,
                    width=320,
                )
                status = gr.Textbox(label="Sampling Info", interactive=False)

        demo.load(
            fn=sampler.init_random,
            inputs=[steps, cfg_scale, method],
            outputs=[digit, seed, output_image, status],
        )

        for comp in (digit, steps, cfg_scale, method, seed):
            comp.input(
                fn=sampler.generate,
                inputs=[digit, steps, cfg_scale, method, seed],
                outputs=[output_image, status],
            )

        randomize_btn.click(
            fn=sampler.randomize_noise,
            inputs=[digit, steps, cfg_scale, method],
            outputs=[seed, output_image, status],
        )
        generate_btn.click(
            fn=sampler.generate,
            inputs=[digit, steps, cfg_scale, method, seed],
            outputs=[output_image, status],
        )

    return demo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradio UI for Conditional SVHN Rectified Flow")
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    p.add_argument("--device", type=str, default="auto", help="auto | tpu | cuda | mps | cpu")
    p.add_argument("--dtype", type=str, default="fp32", help="bf16 | fp32")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sampler = SVHNSampler(
        checkpoint_path=args.checkpoint,
        device_str=args.device,
        dtype_str=args.dtype,
    )
    demo = build_ui(sampler)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
