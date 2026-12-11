"""Train Conditional 1-Rectified Flow (or 2-Rectified Flow via --reflow-from) on SVHN, MNIST, or CIFAR-10."""

import argparse
from copy import deepcopy
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import save_image
import yaml

from rflow.device import autocast_context, get_device, get_dtype, maybe_compile, sync_device
from rflow.flow import generate_reflow_pairs, rectified_flow_loss, sample_ode
from rflow.model import TimeUNet
from rflow.plotting import plot_training_curves


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None, help="Optional YAML config file")
    pre_args, _ = pre.parse_known_args()

    p = argparse.ArgumentParser(
        description="Train Conditional Rectified Flow on SVHN, MNIST, or CIFAR-10",
        parents=[pre],
    )
    p.add_argument("--dataset", choices=["svhn", "cifar10", "mnist"], default="cifar10")
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--out-dir", type=str, default="./outputs")
    p.add_argument("--device", type=str, default="auto", help="auto | tpu | cuda | mps | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | bf16 | fp32")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (backend='tpu' on TPU)")
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--t-sampling", choices=["uniform", "logit_normal"], default="logit_normal")
    p.add_argument("--cond-drop-prob", type=float, default=0.1, help="CFG label dropout probability")
    p.add_argument("--cfg-scale", type=float, default=2.0, help="CFG scale for sampling & Reflow")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100, help="Print step progress every N steps")
    p.add_argument("--sample-every", type=int, default=5)
    p.add_argument("--sample-steps", type=int, default=20)
    p.add_argument("--no-plot", action="store_true", help="Skip generating loss_curve.png at end")
    p.add_argument("--reflow-from", type=str, default=None, help="Checkpoint path for 2-RF Reflow")
    p.add_argument("--reflow-pairs", type=int, default=50000)
    p.add_argument("--reflow-steps", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=0, help="Stop after N steps (0 = full epochs)")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic tensors (offline smoke test)")
    p.add_argument("--seed", type=int, default=42)

    if pre_args.config is not None:
        with open(pre_args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        valid_keys = {action.dest for action in p._actions}
        unknown = set(cfg) - valid_keys
        if unknown:
            raise ValueError(f"Unknown keys in config {pre_args.config}: {sorted(unknown)}")
        p.set_defaults(**cfg)

    return p.parse_args()


def build_dataloader(args: argparse.Namespace, device: torch.device) -> DataLoader:
    if args.synthetic:
        n = max(args.batch_size * 4, 64)
        ds = TensorDataset(
            torch.randn(n, 3, 32, 32),
            torch.randint(0, args.num_classes, (n,), dtype=torch.long),
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    tf_ops = []
    if args.dataset == "cifar10":
        tf_ops.append(transforms.RandomHorizontalFlip())
    elif args.dataset == "mnist":
        # Match SVHN dimensionality (3x32x32) for domain adaptation / TTA compatibility.
        tf_ops.extend([
            transforms.Resize((32, 32)),
            transforms.Grayscale(num_output_channels=3),
        ])
    tf_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    tf = transforms.Compose(tf_ops)
    if args.dataset == "svhn":
        ds = datasets.SVHN(root=args.data_dir, split="train", download=True, transform=tf)
    elif args.dataset == "mnist":
        ds = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=tf)
    else:
        ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=tf)

    # drop_last=True keeps batch shapes static, avoiding XLA/TorchTPU recompilation.
    return DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(2 if args.num_workers > 0 else None),
    )


@torch.no_grad()
def update_ema(
    ema_params: list[torch.Tensor],
    model_params: list[torch.Tensor],
    decay: float,
) -> None:
    src_params = [p.detach().to(dtype=ema_p.dtype) for ema_p, p in zip(ema_params, model_params)]
    try:
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, src_params, alpha=1.0 - decay)
    except (RuntimeError, NotImplementedError):
        for ema_p, p in zip(ema_params, src_params):
            ema_p.mul_(decay).add_(p, alpha=1.0 - decay)


def save_sample_grid(
    model: torch.nn.Module,
    out_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    steps: int,
    num_classes: int,
    cfg_scale: float,
    seed: int = 0,
) -> None:
    """Save an 8x<num_classes> class-conditioned grid (each column is one class 0..9)."""
    model.eval()
    rows = 8
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z0 = torch.randn(rows * num_classes, 3, 32, 32, generator=gen).to(
        device=device, dtype=dtype if device.type == "tpu" else torch.float32
    )
    y = torch.arange(num_classes, device=device, dtype=torch.long).repeat(rows)
    with autocast_context(device, dtype):
        imgs = sample_ode(
            model,
            z0,
            y=y,
            steps=steps,
            method="euler",
            cfg_scale=cfg_scale,
            null_class=num_classes,
        )
    imgs = ((imgs.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
    save_image(imgs, out_path, nrow=num_classes)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)
    out_dir = Path(args.out_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running on device={device}, dtype={dtype}, compile={args.compile}, dataset={args.dataset}")

    model = TimeUNet(
        in_channels=3, base_channels=args.base_channels, num_classes=args.num_classes
    ).to(device=device)
    if device.type == "tpu" and dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)

    if args.reflow_from is not None:
        ckpt = torch.load(args.reflow_from, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["ema_state_dict"])
        print(f"Generating {args.reflow_pairs} conditional Reflow pairs from {args.reflow_from}...")
        reflow_model = maybe_compile(model, device, args.compile)
        x0_all, x1_all, y_all = generate_reflow_pairs(
            reflow_model,
            num_samples=args.reflow_pairs,
            batch_size=args.batch_size,
            num_classes=args.num_classes,
            steps=args.reflow_steps,
            method="heun",
            cfg_scale=args.cfg_scale,
            device=device,
            dtype=dtype if device.type == "tpu" else torch.float32,
        )
        loader = DataLoader(
            TensorDataset(x1_all, x0_all, y_all),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
        )
        is_reflow = True
    else:
        loader = build_dataloader(args, device)
        is_reflow = False

    ema_model = deepcopy(model).float().eval()
    ema_params = list(ema_model.parameters())
    model_params = list(model.parameters())
    train_model = maybe_compile(model, device, args.compile)
    optimizer = torch.optim.AdamW(model_params, lr=args.lr, weight_decay=1e-4)

    metrics_csv = out_dir / "metrics.csv"
    step_csv = out_dir / "step_metrics.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as mf:
        csv.writer(mf).writerow(["epoch", "global_step", "loss", "time_s", "samples_per_sec", "lr"])
    with step_csv.open("w", newline="", encoding="utf-8") as sf:
        csv.writer(sf).writerow(["epoch", "global_step", "loss", "samples_per_sec"])

    total_steps_per_epoch = len(loader)
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        sync_device(device)
        t_start = time.perf_counter()
        t_log = t_start
        running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        steps_in_epoch = 0
        steps_since_log = 0

        for batch in loader:
            if is_reflow:
                x1, x0, y = batch
                x0 = x0.to(device=device, dtype=dtype if device.type == "tpu" else torch.float32, non_blocking=True)
            else:
                x1, y = batch
                x0 = None
            x1 = x1.to(device=device, dtype=dtype if device.type == "tpu" else torch.float32, non_blocking=True)
            y = torch.as_tensor(y, device=device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, dtype):
                loss = rectified_flow_loss(
                    train_model,
                    x1,
                    y=y,
                    x0=x0,
                    t_sampling=args.t_sampling,
                    cond_drop_prob=args.cond_drop_prob,
                    null_class=args.num_classes,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_params, 1.0)
            optimizer.step()
            update_ema(ema_params, model_params, args.ema_decay)

            running_loss_t = running_loss_t + loss.detach().float()
            steps_in_epoch += 1
            steps_since_log += 1
            global_step += 1

            hit_max = args.max_steps > 0 and global_step >= args.max_steps
            if (args.log_every > 0 and steps_in_epoch % args.log_every == 0) or hit_max:
                sync_device(device)
                now = time.perf_counter()
                step_loss = float(loss.detach().cpu())
                interval_sps = (steps_since_log * args.batch_size) / max(now - t_log, 1e-6)
                print(
                    f"Epoch {epoch:03d}/{args.epochs:03d} | "
                    f"step {steps_in_epoch:04d}/{total_steps_per_epoch:04d} (global {global_step:05d}) | "
                    f"loss={step_loss:.5f} | {interval_sps:.1f} samples/s",
                    flush=True,
                )
                with step_csv.open("a", newline="", encoding="utf-8") as sf:
                    csv.writer(sf).writerow([epoch, global_step, f"{step_loss:.6f}", f"{interval_sps:.2f}"])
                t_log = now
                steps_since_log = 0

            if hit_max:
                break

        sync_device(device)
        elapsed = time.perf_counter() - t_start
        avg_loss = float(running_loss_t.cpu()) / max(steps_in_epoch, 1)
        epoch_sps = (steps_in_epoch * args.batch_size) / max(elapsed, 1e-6)
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | loss={avg_loss:.5f} | "
            f"time={elapsed:.2f}s | {epoch_sps:.1f} samples/s",
            flush=True,
        )
        with metrics_csv.open("a", newline="", encoding="utf-8") as mf:
            csv.writer(mf).writerow([
                epoch,
                global_step,
                f"{avg_loss:.6f}",
                f"{elapsed:.3f}",
                f"{epoch_sps:.2f}",
                f"{args.lr:.6g}",
            ])

        if epoch % args.sample_every == 0 or epoch == args.epochs or (args.max_steps > 0 and global_step >= args.max_steps):
            grid_path = out_dir / f"samples_epoch_{epoch:03d}.png"
            sample_model = deepcopy(ema_model).to(dtype=dtype) if (device.type == "tpu" and dtype == torch.bfloat16) else ema_model
            save_sample_grid(
                sample_model,
                grid_path,
                device,
                dtype,
                steps=args.sample_steps,
                num_classes=args.num_classes,
                cfg_scale=args.cfg_scale,
                seed=args.seed,
            )
            ckpt_path = out_dir / ("ckpt_2rf.pt" if is_reflow else "ckpt_1rf.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                },
                ckpt_path,
            )

        if args.max_steps > 0 and global_step >= args.max_steps:
            print(f"Reached --max-steps={args.max_steps}; stopping early.", flush=True)
            break

    if not args.no_plot:
        plot_path = plot_training_curves(metrics_csv, out_dir / "loss_curve.png", step_csv=step_csv)
        print(f"Saved training plot to {plot_path}", flush=True)


if __name__ == "__main__":
    main()
