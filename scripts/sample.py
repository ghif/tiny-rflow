"""Generate class-conditional NFE comparison grids from a Rectified Flow checkpoint."""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torchvision.utils import save_image

from rflow.device import autocast_context, get_device, get_dtype, maybe_compile, sync_device
from rflow.flow import sample_ode
from rflow.model import TimeUNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample from a Conditional Rectified Flow checkpoint")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out", type=str, default="./outputs/nfe_comparison.png")
    p.add_argument("--device", type=str, default="auto", help="auto | tpu | cuda | mps | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | bf16 | fp32")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (backend='tpu' on TPU)")
    p.add_argument("--method", choices=["euler", "heun"], default="euler")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 4, 10, 25, 50])
    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--class-id", type=int, default=None, help="Specific class 0..9 (default: all 0..9)")
    p.add_argument("--num-samples", type=int, default=10, help="Images per step-count row")
    p.add_argument(
        "--grid-columns",
        type=int,
        default=None,
        help="Images per grid row (defaults to --num-samples)",
    )
    p.add_argument("--vae-id", type=str, default=None, help="Optional HF VAE ID (defaults to ckpt args)")
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


@torch.no_grad()
def _decode_if_needed(imgs: torch.Tensor, vae: torch.nn.Module | None, batch_size: int = 16) -> torch.Tensor:
    if vae is None:
        return ((imgs.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
    vae_device = next(vae.parameters()).device
    decoded = []
    latents = imgs.float() / 0.18215
    for i in range(0, latents.shape[0], batch_size):
        dec = vae.decode(latents[i : i + batch_size].to(vae_device)).sample
        decoded.append(((dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu())
    return torch.cat(decoded, dim=0)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", {})
    in_channels = ckpt_args.get("in_channels", 3)
    base_channels = ckpt_args.get("base_channels", 64)
    num_classes = ckpt_args.get("num_classes", 10)
    vae_id = args.vae_id if args.vae_id is not None else ckpt_args.get("vae_id")

    vae = None
    if vae_id is not None:
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(vae_id).to(device=device, dtype=torch.float32).eval()
        for p in vae.parameters():
            p.requires_grad_(False)

    model = TimeUNet(
        in_channels=in_channels, base_channels=base_channels, num_classes=num_classes
    ).to(device=device)
    model.load_state_dict(ckpt["ema_state_dict"])
    if device.type == "tpu" and dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)
    model.eval()
    eval_model = maybe_compile(model, device, args.compile)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    z0 = torch.randn(args.num_samples, in_channels, 32, 32, generator=gen).to(
        device=device, dtype=dtype if device.type == "tpu" else torch.float32
    )
    if num_classes <= 0:
        y = None
        eff_cfg = 1.0
    elif args.class_id is not None:
        y = torch.full((args.num_samples,), args.class_id, device=device, dtype=torch.long)
        eff_cfg = args.cfg_scale
    else:
        y = torch.arange(args.num_samples, device=device, dtype=torch.long) % num_classes
        eff_cfg = args.cfg_scale

    if args.compile:
        with autocast_context(device, dtype):
            _ = sample_ode(
                eval_model, z0, y=y, steps=1, method=args.method,
                cfg_scale=eff_cfg, null_class=max(num_classes, 0),
            )
        sync_device(device)

    rows = []
    for n_steps in args.steps:
        sync_device(device)
        t0 = time.perf_counter()
        with autocast_context(device, dtype):
            imgs = sample_ode(
                eval_model,
                z0,
                y=y,
                steps=n_steps,
                method=args.method,
                cfg_scale=eff_cfg,
                null_class=max(num_classes, 0),
            )
        sync_device(device)
        dt = time.perf_counter() - t0
        print(f"method={args.method} | cfg={eff_cfg:.1f} | steps={n_steps:2d} | time={dt:.3f}s")
        rows.append(_decode_if_needed(imgs, vae))

    grid = torch.cat(rows, dim=0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid_columns = args.num_samples if args.grid_columns is None else args.grid_columns
    if not 1 <= grid_columns <= args.num_samples:
        raise ValueError("--grid-columns must be between 1 and --num-samples")
    save_image(grid, out_path, nrow=grid_columns)
    print(f"Saved conditional NFE comparison grid to {out_path}")


if __name__ == "__main__":
    main()
