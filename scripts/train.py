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
    p.add_argument("--dataset", type=str, default="cifar10")
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--latent-path", type=str, default=None, help="Pre-encoded latent .pt path (N, C, H, W)")
    p.add_argument("--vae-id", type=str, default=None, help="Optional HF VAE ID for decoding latent samples")
    p.add_argument("--out-dir", type=str, default="./outputs")
    p.add_argument("--device", type=str, default="auto", help="auto | tpu | cuda | mps | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | bf16 | fp32")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (backend='tpu' on TPU)")
    p.add_argument("--in-channels", type=int, default=3)
    p.add_argument("--image-size", type=int, default=32)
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
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume training from")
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


class _TPUResidentChestMNISTLoader:
    """Iterate shuffled static-shape uint8 batches directly from TPU HBM."""

    def __init__(self, data_dir: str, image_size: int, in_channels: int, batch_size: int, device: torch.device) -> None:
        import numpy as np
        from medmnist import ChestMNIST

        Path(data_dir).mkdir(parents=True, exist_ok=True)
        npz_path = Path(data_dir) / f"chestmnist_{image_size}.npz"
        if not npz_path.exists():
            ChestMNIST(root=data_dir, split="train", size=image_size, download=True)
        with np.load(npz_path) as data:
            imgs = data["train_images"]  # (N, H, W) uint8
        t_imgs = torch.from_numpy(np.ascontiguousarray(imgs)).unsqueeze(1)
        if in_channels != 1:
            t_imgs = t_imgs.expand(-1, in_channels, -1, -1).contiguous()
        self.images = t_imgs.to(device=device)
        self.batch_size = batch_size
        self.num_batches = self.images.shape[0] // batch_size
        self.device = device

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        perm = torch.randperm(self.images.shape[0], device="cpu").to(self.device)
        shuffled = self.images.index_select(0, perm)
        for i in range(self.num_batches):
            yield shuffled[i * self.batch_size : (i + 1) * self.batch_size].clone(), None


def build_dataloader(args: argparse.Namespace, device: torch.device) -> DataLoader | _TPUResidentChestMNISTLoader:
    if args.synthetic:
        n = max(args.batch_size * 4, 64)
        labels = (
            torch.randint(0, args.num_classes, (n,), dtype=torch.long)
            if args.num_classes > 0
            else torch.zeros(n, dtype=torch.long)
        )
        ds = TensorDataset(torch.randn(n, args.in_channels, args.image_size, args.image_size), labels)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    if args.latent_path is not None:
        payload = torch.load(args.latent_path, map_location="cpu", weights_only=True)
        latents = payload["latents"] if isinstance(payload, dict) else payload
        labels = torch.zeros(len(latents), dtype=torch.long)
        ds = TensorDataset(latents, labels)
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

    if args.dataset == "chestmnist":
        if device.type == "tpu" and args.num_classes <= 0:
            return _TPUResidentChestMNISTLoader(
                data_dir=args.data_dir,
                image_size=args.image_size,
                in_channels=args.in_channels,
                batch_size=args.batch_size,
                device=device,
            )
        from medmnist import ChestMNIST

        Path(args.data_dir).mkdir(parents=True, exist_ok=True)
        norm_mean = (0.5,) * args.in_channels
        norm_std = (0.5,) * args.in_channels
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ])
        npz_path = Path(args.data_dir) / f"chestmnist_{args.image_size}.npz"
        ds = ChestMNIST(
            root=args.data_dir,
            split="train",
            size=args.image_size,
            download=not npz_path.exists(),
            transform=tf,
        )
    else:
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


@torch.no_grad()
def decode_latents_if_needed(
    imgs: torch.Tensor,
    vae: torch.nn.Module | None,
    batch_size: int = 16,
) -> torch.Tensor:
    if vae is None:
        return ((imgs.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
    vae_device = next(vae.parameters()).device
    decoded = []
    latents = imgs.float() / 0.18215
    for i in range(0, latents.shape[0], batch_size):
        chunk = latents[i : i + batch_size].to(vae_device)
        dec = vae.decode(chunk).sample
        decoded.append(((dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu())
    return torch.cat(decoded, dim=0)


def save_sample_grid(
    model: torch.nn.Module,
    out_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    steps: int,
    in_channels: int,
    image_size: int,
    num_classes: int,
    cfg_scale: float,
    seed: int = 0,
    vae: torch.nn.Module | None = None,
) -> None:
    """Save an 8x<num_classes> class-conditioned (or 8x8 unconditional) sample grid."""
    model.eval()
    rows = 8
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if num_classes > 0:
        n_samples = rows * num_classes
        nrow = num_classes
        y = torch.arange(num_classes, device=device, dtype=torch.long).repeat(rows)
        eff_cfg = cfg_scale
    else:
        n_samples = 64
        nrow = 8
        y = None
        eff_cfg = 1.0
    z0 = torch.randn(n_samples, in_channels, image_size, image_size, generator=gen).to(
        device=device, dtype=dtype if device.type == "tpu" else torch.float32
    )
    with autocast_context(device, dtype):
        imgs = sample_ode(
            model,
            z0,
            y=y,
            steps=steps,
            method="euler",
            cfg_scale=eff_cfg,
            null_class=max(num_classes, 0),
        )
    imgs = decode_latents_if_needed(imgs, vae)
    save_image(imgs, out_path, nrow=nrow)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)
    out_dir = Path(args.out_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running on device={device}, dtype={dtype}, compile={args.compile}, dataset={args.dataset}")

    vae = None
    if args.vae_id is not None:
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(args.vae_id).to(device=device, dtype=torch.float32).eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        print(f"Loaded VAE decoder: {args.vae_id}")

    model = TimeUNet(
        in_channels=args.in_channels, base_channels=args.base_channels, num_classes=args.num_classes
    ).to(device=device)
    if device.type == "tpu" and dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)

    if args.reflow_from is not None:
        ckpt = torch.load(args.reflow_from, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["ema_state_dict"])
        print(f"Generating {args.reflow_pairs} Reflow pairs from {args.reflow_from}...")
        reflow_model = maybe_compile(model, device, args.compile)
        x0_all, x1_all, y_all = generate_reflow_pairs(
            reflow_model,
            num_samples=args.reflow_pairs,
            batch_size=args.batch_size,
            num_classes=args.num_classes,
            image_shape=(args.in_channels, args.image_size, args.image_size),
            steps=args.reflow_steps,
            method="heun",
            cfg_scale=args.cfg_scale,
            device=device,
            dtype=dtype if device.type == "tpu" else torch.float32,
            clamp_range=None if args.in_channels == 4 else (-1.0, 1.0),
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
    optimizer = torch.optim.AdamW(model_params, lr=args.lr, weight_decay=1e-4)

    start_epoch = 1
    global_step = 0
    if args.resume is not None:
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(r_ckpt["model_state_dict"])
        ema_model.load_state_dict(r_ckpt["ema_state_dict"])
        if "optimizer_state_dict" in r_ckpt:
            optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
        start_epoch = int(r_ckpt.get("epoch", 0)) + 1
        global_step = int(r_ckpt.get("global_step", 0))
        print(f"Resumed from {args.resume} at epoch={start_epoch}, global_step={global_step}")

    target_dtype = dtype if device.type == "tpu" else torch.float32
    cond_drop_prob = 0.0 if args.num_classes <= 0 else args.cond_drop_prob
    null_class = max(args.num_classes, 0)

    if args.compile and device.type == "tpu":
        def _loss_step(x1_in: torch.Tensor, y_in: torch.Tensor | None, x0_in: torch.Tensor | None) -> torch.Tensor:
            if x1_in.dtype == torch.uint8:
                x1_in = x1_in.to(dtype=target_dtype) * (1.0 / 127.5) - 1.0
            return rectified_flow_loss(
                model,
                x1_in,
                y=y_in,
                x0=x0_in,
                t_sampling=args.t_sampling,
                cond_drop_prob=cond_drop_prob,
                null_class=null_class,
            )

        compiled_loss_step = torch.compile(_loss_step, backend="tpu")
    else:
        train_model = maybe_compile(model, device, args.compile)

        def compiled_loss_step(x1_in: torch.Tensor, y_in: torch.Tensor | None, x0_in: torch.Tensor | None) -> torch.Tensor:
            if x1_in.dtype == torch.uint8:
                x1_in = x1_in.to(dtype=target_dtype) * (1.0 / 127.5) - 1.0
            return rectified_flow_loss(
                train_model,
                x1_in,
                y=y_in,
                x0=x0_in,
                t_sampling=args.t_sampling,
                cond_drop_prob=cond_drop_prob,
                null_class=null_class,
            )

    metrics_csv = out_dir / "metrics.csv"
    step_csv = out_dir / "step_metrics.csv"
    if args.resume is None or not metrics_csv.exists():
        with metrics_csv.open("w", newline="", encoding="utf-8") as mf:
            csv.writer(mf).writerow(["epoch", "global_step", "loss", "time_s", "samples_per_sec", "lr"])
    if args.resume is None or not step_csv.exists():
        with step_csv.open("w", newline="", encoding="utf-8") as sf:
            csv.writer(sf).writerow(["epoch", "global_step", "loss", "samples_per_sec"])

    total_steps_per_epoch = len(loader)
    for epoch in range(start_epoch, args.epochs + 1):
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
                x0 = x0.to(device=device, dtype=target_dtype, non_blocking=True)
            else:
                x1, y = batch
                x0 = None
            if x1.device.type != device.type:
                x1 = x1.to(device=device, dtype=target_dtype, non_blocking=True)
            y_in = None if args.num_classes <= 0 or y is None else torch.as_tensor(y, device=device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, dtype):
                loss = compiled_loss_step(x1, y_in, x0)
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
                in_channels=args.in_channels,
                image_size=args.image_size,
                num_classes=args.num_classes,
                cfg_scale=args.cfg_scale,
                seed=args.seed,
                vae=vae,
            )
            ckpt_path = out_dir / ("ckpt_2rf.pt" if is_reflow else "ckpt_1rf.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                    "epoch": epoch,
                    "global_step": global_step,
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
