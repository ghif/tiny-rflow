"""Generate a seamless closed-loop SLERP interpolation GIF across 5 LSUN Bedroom samples."""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from rflow.device import autocast_context, sync_device
from rflow.flow import sample_ode
from scripts.app import _default_device, load_sampler_model, resolve_checkpoint, slerp


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _add_header_banner(img: Image.Image, text: str, banner_h: int = 40) -> Image.Image:
    w, h = img.size
    canvas = Image.new("RGB", (w, h + banner_h), color=(24, 26, 32))
    canvas.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((w - tw) // 2, (banner_h - th) // 2 - 2), text, fill=(245, 247, 250), font=font)
    return canvas


def _tensor_batch_to_pils(imgs: torch.Tensor, display_size: int = 320) -> list[Image.Image]:
    imgs_cpu = ((imgs.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
    pils: list[Image.Image] = []
    for i in range(imgs_cpu.shape[0]):
        arr = (imgs_cpu[i].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
        if display_size and display_size != pil_img.width:
            pil_img = pil_img.resize((display_size, display_size), Image.Resampling.BILINEAR)
        pils.append(pil_img)
    return pils


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create a 5-sample SLERP interpolation GIF for LSUN Bedroom")
    p.add_argument("--checkpoint", type=str, default=None, help="Optional LSUN checkpoint path")
    p.add_argument("--out", type=str, default="images/lsun_bedroom_interp.gif", help="Output GIF path")
    p.add_argument("--seeds", type=int, nargs=5, default=[42, 123, 256, 512, 777], help="5 noise seeds")
    p.add_argument("--frames-per-edge", type=int, default=16, help="Frames per transition between samples")
    p.add_argument("--steps", type=int, default=25, help="ODE sampling steps (NFE)")
    p.add_argument("--method", choices=["euler", "heun"], default="euler")
    p.add_argument("--size", type=int, default=320, help="Display image size in pixels")
    p.add_argument("--device", type=str, default=_default_device())
    p.add_argument("--dtype", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path, source_label = resolve_checkpoint("lsun_bedroom", explicit_path=args.checkpoint)
    print(f"Using checkpoint: {source_label}", flush=True)

    model, vae, device, dtype, in_channels, _, _ = load_sampler_model(
        ckpt_path, device_str=args.device, dtype_str=args.dtype
    )
    if vae is None:
        raise RuntimeError("Expected an SD VAE decoder on the LSUN Bedroom checkpoint.")
    scaling = float(getattr(vae.config, "scaling_factor", 0.18215))

    # Pre-sample the 5 endpoint noise tensors on CPU for deterministic reproducibility
    z_endpoints = [
        torch.randn(1, in_channels, 32, 32, generator=torch.Generator(device="cpu").manual_seed(s))
        for s in args.seeds
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []
    n_samples = len(args.seeds)
    t_total = time.perf_counter()

    for i in range(n_samples):
        j = (i + 1) % n_samples
        alphas = [k / args.frames_per_edge for k in range(args.frames_per_edge)]
        z_batch = torch.cat([slerp(z_endpoints[i], z_endpoints[j], a) for a in alphas], dim=0).to(
            device=device, dtype=dtype if device.type == "tpu" else torch.float32
        )

        sync_device(device)
        t0 = time.perf_counter()
        with torch.no_grad(), autocast_context(device, dtype):
            latents = sample_ode(
                model,
                z_batch,
                y=None,
                steps=args.steps,
                method=args.method,
                cfg_scale=1.0,
                null_class=0,
            )
            # Decode in chunks of 4 to keep MPS peak memory comfortable
            decoded_chunks = [
                vae.decode(latents[k : k + 4].float() / scaling, return_dict=False)[0].cpu()
                for k in range(0, latents.shape[0], 4)
            ]
            imgs = torch.cat(decoded_chunks, dim=0)
        sync_device(device)
        dt = time.perf_counter() - t0
        print(f"Transition {i + 1} -> {j + 1} ({len(alphas)} frames) rendered in {dt:.2f}s", flush=True)

        pils = _tensor_batch_to_pils(imgs, display_size=args.size)
        for alpha, pil_img in zip(alphas, pils):
            title = f"LSUN Bedroom 2-RF — Sample {i + 1} → {j + 1} (α = {alpha:.2f})"
            frames.append(_add_header_banner(pil_img, title))
            durations.append(350 if alpha == 0.0 else 80)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(
        f"Saved {out_path} ({len(frames)} frames, size={frames[0].size}) in {time.perf_counter() - t_total:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
