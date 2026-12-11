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
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ckpt_args = ckpt.get("args", {})
    base_channels = ckpt_args.get("base_channels", 64)
    num_classes = ckpt_args.get("num_classes", 10)

    model = TimeUNet(
        in_channels=3, base_channels=base_channels, num_classes=num_classes
    ).to(device=device)
    model.load_state_dict(ckpt["ema_state_dict"])
    if device.type == "tpu" and dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)
    model.eval()
    eval_model = maybe_compile(model, device, args.compile)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    z0 = torch.randn(args.num_samples, 3, 32, 32, generator=gen).to(
        device=device, dtype=dtype if device.type == "tpu" else torch.float32
    )
    if args.class_id is not None:
        y = torch.full((args.num_samples,), args.class_id, device=device, dtype=torch.long)
    else:
        y = torch.arange(args.num_samples, device=device, dtype=torch.long) % num_classes

    if args.compile:
        with autocast_context(device, dtype):
            _ = sample_ode(
                eval_model, z0, y=y, steps=1, method=args.method,
                cfg_scale=args.cfg_scale, null_class=num_classes,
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
                cfg_scale=args.cfg_scale,
                null_class=num_classes,
            )
        sync_device(device)
        dt = time.perf_counter() - t0
        print(f"method={args.method} | cfg={args.cfg_scale:.1f} | steps={n_steps:2d} | time={dt:.3f}s")
        rows.append(((imgs.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu())

    grid = torch.cat(rows, dim=0)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, out_path, nrow=args.num_samples)
    print(f"Saved conditional NFE comparison grid to {out_path}")


if __name__ == "__main__":
    main()
