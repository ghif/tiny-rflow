"""Train and evaluate in-domain (PneumoniaMNIST -> PneumoniaMNIST) or zero-shot
(ChestMNIST -> PneumoniaMNIST) classifier baselines prior to Rectified Flow TTA.
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from rflow.classifier import build_classifier, compute_binary_metrics, compute_multilabel_auroc
from rflow.device import autocast_context, get_device, get_dtype, maybe_compile, sync_device

CHESTMNIST_PNEUMONIA_IDX = 6


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PneumoniaMNIST in-domain & zero-shot classification baseline")
    p.add_argument("--mode", choices=["in-domain", "zero-shot"], default="in-domain")
    p.add_argument("--arch", choices=["resnet18", "densenet121"], default="densenet121")
    p.add_argument("--pretrained", action="store_true", help="Initialize backbone with ImageNet weights")
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--out-dir", type=str, default="./outputs/pneumonia_baseline")
    p.add_argument("--device", type=str, default="auto", help="auto | tpu | cuda | mps | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | bf16 | fp32")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (backend='tpu' on TPU)")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--pos-weight", choices=["none", "auto"], default="none")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint for --eval-only")
    p.add_argument("--eval-only", action="store_true", help="Skip training and evaluate --checkpoint")
    p.add_argument("--max-steps", type=int, default=0, help="Stop training after N steps (0 = full epochs)")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic tensors for offline smoke tests")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _load_medmnist_arrays(
    dataset: str, split: str, data_dir: str, image_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Load (N, 1, H, W) uint8 images and (N, C) float32 labels from MedMNIST npz."""
    from medmnist import ChestMNIST, PneumoniaMNIST

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    cls = ChestMNIST if dataset == "chestmnist" else PneumoniaMNIST
    npz_path = Path(data_dir) / f"{dataset}_{image_size}.npz"
    if not npz_path.exists():
        cls(root=data_dir, split=split, size=image_size, download=True)
    with np.load(npz_path) as data:
        imgs = np.ascontiguousarray(data[f"{split}_images"])
        labels = np.ascontiguousarray(data[f"{split}_labels"]).astype(np.float32)
    if imgs.ndim == 3:
        imgs = imgs[:, None, :, :]
    return imgs, labels


class _FastTensorBatcher:
    """Iterate static-shape uint8 batches (from TPU HBM or CPU RAM) with optional shuffle."""

    def __init__(
        self,
        images_u8: np.ndarray,
        labels_f32: np.ndarray,
        batch_size: int,
        device: torch.device,
        shuffle: bool,
        drop_last: bool,
    ) -> None:
        self.images = torch.from_numpy(images_u8)
        self.labels = torch.from_numpy(labels_f32)
        if device.type == "tpu":
            self.images = self.images.to(device=device)
            self.labels = self.labels.to(device=device)
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle
        self.drop_last = drop_last
        n = self.images.shape[0]
        self.num_batches = (n // batch_size) if drop_last else ((n + batch_size - 1) // batch_size)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        n = self.images.shape[0]
        if self.shuffle:
            perm = torch.randperm(n, device="cpu")
            if self.device.type == "tpu":
                perm = perm.to(self.device)
            imgs = self.images.index_select(0, perm)
            lbls = self.labels.index_select(0, perm)
        else:
            imgs = self.images
            lbls = self.labels

        for i in range(self.num_batches):
            start = i * self.batch_size
            end = min(start + self.batch_size, n)
            yield imgs[start:end].clone(), lbls[start:end].clone()


def _make_synthetic_batcher(
    num_samples: int,
    num_classes: int,
    image_size: int,
    batch_size: int,
    device: torch.device,
    shuffle: bool,
    drop_last: bool,
    seed: int = 0,
) -> _FastTensorBatcher:
    rng = np.random.default_rng(seed)
    imgs = rng.integers(0, 256, size=(num_samples, 1, image_size, image_size), dtype=np.uint8)
    lbls = rng.integers(0, 2, size=(num_samples, num_classes), dtype=np.int64).astype(np.float32)
    return _FastTensorBatcher(imgs, lbls, batch_size, device, shuffle=shuffle, drop_last=drop_last)


def _normalize_batch(x_u8: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    target_dtype = dtype if device.type == "tpu" else torch.float32
    if x_u8.device.type != device.type:
        x_u8 = x_u8.to(device=device, non_blocking=True)
    return x_u8.to(dtype=target_dtype) * (1.0 / 127.5) - 1.0


@torch.no_grad()
def refresh_bn_stats(
    model: nn.Module,
    loader: _FastTensorBatcher,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Recompute BatchNorm2d running stats (TorchTPU does not update BN buffers in-place)."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d) and m.track_running_stats]
    if not bn_layers:
        return

    sums = {id(m): torch.zeros_like(m.running_mean, dtype=torch.float32) for m in bn_layers}
    sq_sums = {id(m): torch.zeros_like(m.running_var, dtype=torch.float32) for m in bn_layers}
    counts = {id(m): 0 for m in bn_layers}
    handles = []

    def _make_hook(mod: nn.BatchNorm2d):
        def _hook(_mod, inputs):
            x = inputs[0].detach().float()
            n = x.shape[0] * x.shape[2] * x.shape[3]
            sums[id(mod)] += x.sum(dim=(0, 2, 3))
            sq_sums[id(mod)] += (x * x).sum(dim=(0, 2, 3))
            counts[id(mod)] += n

        return _hook

    for m in bn_layers:
        handles.append(m.register_forward_pre_hook(_make_hook(m)))

    was_training = model.training
    model.train()
    try:
        for x_u8, _ in loader:
            x = _normalize_batch(x_u8, device, dtype)
            with autocast_context(device, dtype):
                _ = model(x)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    for m in bn_layers:
        n = max(counts[id(m)], 1)
        mean = sums[id(m)] / n
        var = (sq_sums[id(m)] / n - mean * mean).clamp_min(0.0) * (n / max(n - 1, 1))
        m.running_mean.copy_(mean.to(dtype=m.running_mean.dtype))
        m.running_var.copy_(var.to(dtype=m.running_var.dtype))


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    batcher: _FastTensorBatcher,
    device: torch.device,
    dtype: torch.dtype,
    head_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a batcher and return (y_true, y_prob) numpy arrays."""
    model.eval()
    probs_all, labels_all = [], []
    for x_u8, y in batcher:
        x = _normalize_batch(x_u8, device, dtype)
        with autocast_context(device, dtype):
            logits = model(x)
        if head_idx is not None:
            logits = logits[:, head_idx : head_idx + 1]
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        probs_all.append(probs)
        labels_all.append(y.cpu().numpy())
    return np.concatenate(labels_all, axis=0), np.concatenate(probs_all, axis=0)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold in [0.05, 0.95] maximizing F1 on validation data."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 19):
        m = compute_binary_metrics(y_true, y_prob, threshold=float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(thr)
    return best_thr


def _build_split_batcher(
    dataset: str,
    split: str,
    args: argparse.Namespace,
    device: torch.device,
    shuffle: bool,
    drop_last: bool,
) -> _FastTensorBatcher:
    if args.synthetic:
        n_classes = 14 if dataset == "chestmnist" else 1
        n_samples = max(args.batch_size * 2, 16)
        return _make_synthetic_batcher(
            n_samples, n_classes, args.image_size, args.batch_size, device, shuffle=shuffle, drop_last=drop_last
        )
    imgs, lbls = _load_medmnist_arrays(dataset, split, args.data_dir, args.image_size)
    return _FastTensorBatcher(imgs, lbls, args.batch_size, device, shuffle=shuffle, drop_last=drop_last)


def train_classifier(
    train_dataset: str,
    num_classes: int,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> tuple[nn.Module, Path]:
    """Train classifier on `train_dataset` and return (best_model, ckpt_path)."""
    model = build_classifier(args.arch, num_classes=num_classes, in_channels=1, pretrained=args.pretrained).to(device)
    if device.type == "tpu" and dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)

    train_loader = _build_split_batcher(train_dataset, "train", args, device, shuffle=True, drop_last=True)
    val_loader = _build_split_batcher(train_dataset, "val", args, device, shuffle=False, drop_last=False)

    pos_weight_t = None
    if args.pos_weight == "auto":
        lbls = train_loader.labels.float().cpu()
        pos = lbls.sum(dim=0).clamp_min(1.0)
        neg = (lbls.shape[0] - pos).clamp_min(1.0)
        pos_weight_t = (neg / pos).to(device=device, dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    target_dtype = dtype if device.type == "tpu" else torch.float32
    if args.compile and device.type == "tpu":
        def _train_step(x_u8: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
            x = x_u8.to(dtype=target_dtype) * (1.0 / 127.5) - 1.0
            logits = model(x)
            return criterion(logits.float(), y_in.float())

        compiled_step = torch.compile(_train_step, backend="tpu")
    else:
        eval_model = maybe_compile(model, device, args.compile)

        def compiled_step(x_u8: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
            x = _normalize_batch(x_u8, device, dtype)
            if y_in.device.type != device.type:
                y_in = y_in.to(device=device, non_blocking=True)
            logits = eval_model(x)
            return criterion(logits.float(), y_in.float())

    best_val_auroc = -1.0
    ckpt_path = out_dir / "ckpt_classifier.pt"
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        sync_device(device)
        t0 = time.perf_counter()
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        steps_in_epoch = 0

        for x_u8, y_in in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, dtype):
                loss = compiled_step(x_u8, y_in)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss = running_loss + loss.detach().float()
            steps_in_epoch += 1
            global_step += 1
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        scheduler.step()
        sync_device(device)
        elapsed = time.perf_counter() - t0
        avg_loss = float(running_loss.cpu()) / max(steps_in_epoch, 1)

        if device.type == "tpu":
            refresh_bn_stats(model, train_loader, device, dtype)

        y_val_true, y_val_prob = predict_probs(model, val_loader, device, dtype)
        if num_classes == 1:
            val_auroc = compute_binary_metrics(y_val_true, y_val_prob)["auroc"]
        else:
            val_auroc = compute_multilabel_auroc(y_val_true, y_val_prob)["mean_auroc"]

        is_best = (not np.isnan(val_auroc) and val_auroc >= best_val_auroc) or best_val_auroc < 0
        if is_best:
            best_val_auroc = val_auroc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": args.arch,
                    "num_classes": num_classes,
                    "image_size": args.image_size,
                    "train_dataset": train_dataset,
                    "epoch": epoch,
                    "best_val_auroc": best_val_auroc,
                    "args": vars(args),
                },
                ckpt_path,
            )

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | loss={avg_loss:.5f} | "
            f"val_auroc={val_auroc:.4f} | time={elapsed:.2f}s"
            + (" [best]" if is_best else ""),
            flush=True,
        )
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    return model, ckpt_path


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = "pneumoniamnist" if args.mode == "in-domain" else "chestmnist"
    num_classes = 1 if args.mode == "in-domain" else 14
    head_idx = None if args.mode == "in-domain" else CHESTMNIST_PNEUMONIA_IDX

    print(
        f"Running mode={args.mode}, arch={args.arch}, device={device}, dtype={dtype}, "
        f"compile={args.compile}, train_dataset={train_dataset}",
        flush=True,
    )

    if args.eval_only:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --eval-only is set")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        ckpt_num_classes = int(ckpt.get("num_classes", num_classes))
        model = build_classifier(ckpt.get("arch", args.arch), num_classes=ckpt_num_classes, in_channels=1).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        if device.type == "tpu" and dtype == torch.bfloat16:
            model = model.to(dtype=torch.bfloat16)
        ckpt_path = Path(args.checkpoint)
    else:
        model, ckpt_path = train_classifier(train_dataset, num_classes, args, device, dtype, out_dir)

    results: dict = {
        "mode": args.mode,
        "arch": args.arch,
        "train_dataset": train_dataset,
        "checkpoint": str(ckpt_path),
    }

    if args.mode == "zero-shot":
        chest_test_loader = _build_split_batcher("chestmnist", "test", args, device, shuffle=False, drop_last=False)
        y_ct, p_ct = predict_probs(model, chest_test_loader, device, dtype)
        chest_metrics = compute_multilabel_auroc(y_ct, p_ct)
        results["chestmnist_test"] = {
            "mean_auroc": chest_metrics["mean_auroc"],
            "pneumonia_auroc": chest_metrics["per_class_auroc"][CHESTMNIST_PNEUMONIA_IDX],
        }
        print(
            f"[ChestMNIST test] mean_auroc={chest_metrics['mean_auroc']:.4f} | "
            f"pneumonia_auroc={results['chestmnist_test']['pneumonia_auroc']:.4f}",
            flush=True,
        )

    pneu_val_loader = _build_split_batcher("pneumoniamnist", "val", args, device, shuffle=False, drop_last=False)
    pneu_test_loader = _build_split_batcher("pneumoniamnist", "test", args, device, shuffle=False, drop_last=False)

    y_val, p_val = predict_probs(model, pneu_val_loader, device, dtype, head_idx=head_idx)
    y_test, p_test = predict_probs(model, pneu_test_loader, device, dtype, head_idx=head_idx)

    val_metrics_05 = compute_binary_metrics(y_val, p_val, threshold=0.5)
    best_thr = find_best_f1_threshold(y_val, p_val)
    test_metrics_05 = compute_binary_metrics(y_test, p_test, threshold=0.5)
    test_metrics_opt = compute_binary_metrics(y_test, p_test, threshold=best_thr)

    results["pneumoniamnist_val_thr05"] = val_metrics_05
    results["pneumoniamnist_test_thr05"] = test_metrics_05
    results["pneumoniamnist_test_val_opt_thr"] = test_metrics_opt

    print(
        f"[PneumoniaMNIST val  @ 0.50] AUROC={val_metrics_05['auroc']:.4f} | "
        f"AUPRC={val_metrics_05['auprc']:.4f} | Acc={val_metrics_05['acc']:.4f} | F1={val_metrics_05['f1']:.4f}",
        flush=True,
    )
    print(
        f"[PneumoniaMNIST test @ 0.50] AUROC={test_metrics_05['auroc']:.4f} | "
        f"AUPRC={test_metrics_05['auprc']:.4f} | Acc={test_metrics_05['acc']:.4f} | F1={test_metrics_05['f1']:.4f} | "
        f"Sens={test_metrics_05['sensitivity']:.4f} | Spec={test_metrics_05['specificity']:.4f}",
        flush=True,
    )
    print(
        f"[PneumoniaMNIST test @ {best_thr:.2f}] AUROC={test_metrics_opt['auroc']:.4f} | "
        f"AUPRC={test_metrics_opt['auprc']:.4f} | Acc={test_metrics_opt['acc']:.4f} | F1={test_metrics_opt['f1']:.4f} | "
        f"Sens={test_metrics_opt['sensitivity']:.4f} | Spec={test_metrics_opt['specificity']:.4f}",
        flush=True,
    )

    results_path = out_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
