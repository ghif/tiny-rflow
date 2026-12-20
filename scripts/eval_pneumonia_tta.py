"""Evaluate ChestMNIST -> PneumoniaMNIST Test-Time Adaptation (No Adapt, BN-Adapt, TENT, RF-TTA)."""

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
from torchvision.utils import save_image

from rflow.classifier import build_classifier, compute_binary_metrics
from rflow.device import autocast_context, get_device, get_dtype, maybe_compile, sync_device
from rflow.model import TimeUNet
from rflow.tta import (
    predict_bn_adapt,
    predict_no_adapt,
    predict_tent,
    rf_tta_step,
    select_bn_layers,
)

CHESTMNIST_PNEUMONIA_IDX = 6


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ChestMNIST -> PneumoniaMNIST Rectified Flow TTA evaluation")
    p.add_argument("--rf-checkpoint", type=str, default="outputs/chestmnist_tpu/chestmnist/ckpt_1rf.pt")
    p.add_argument("--cls-checkpoint", type=str, default="outputs/pneumonia_zeroshot_densenet121/ckpt_classifier.pt")
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--out-dir", type=str, default="./outputs/pneumonia_tta_densenet121")
    p.add_argument("--device", type=str, default="auto", help="auto | tpu | cuda | mps | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | bf16 | fp32")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on RF model")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--steps", type=int, default=8, help="Euler integration steps K for RF-TTA")
    p.add_argument("--t0-grid", type=float, nargs="+", default=[0.65, 0.75, 0.85])
    p.add_argument("--eta-grid", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    p.add_argument("--lam-bn", type=float, default=1.0)
    p.add_argument("--lam-anat", type=float, default=1.0)
    p.add_argument("--bn-scope", choices=["early", "all"], default="early")
    p.add_argument("--synthetic", action="store_true", help="Run offline synthetic smoke test")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _load_pneumonia_batches(
    split: str,
    data_dir: str,
    image_size: int,
    batch_size: int,
    synthetic: bool,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if synthetic:
        rng = np.random.default_rng(0 if split == "val" else 1)
        n = max(batch_size * 2, 16)
        imgs = rng.integers(0, 256, size=(n, 1, image_size, image_size), dtype=np.uint8)
        lbls = rng.integers(0, 2, size=(n, 1), dtype=np.int64).astype(np.float32)
    else:
        from medmnist import PneumoniaMNIST

        npz_path = Path(data_dir) / f"pneumoniamnist_{image_size}.npz"
        if not npz_path.exists():
            PneumoniaMNIST(root=data_dir, split=split, size=image_size, download=True)
        with np.load(npz_path) as data:
            imgs = np.ascontiguousarray(data[f"{split}_images"])
            lbls = np.ascontiguousarray(data[f"{split}_labels"]).astype(np.float32)
        if imgs.ndim == 3:
            imgs = imgs[:, None, :, :]

    t_imgs = torch.from_numpy(imgs)
    t_lbls = torch.from_numpy(lbls)
    batches = []
    for i in range(0, len(t_imgs), batch_size):
        batches.append((t_imgs[i : i + batch_size], t_lbls[i : i + batch_size]))
    return batches


def evaluate_rf_tta(
    rf_model: torch.nn.Module,
    classifier: torch.nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    bn_layers: list[torch.nn.BatchNorm2d],
    device: torch.device,
    dtype: torch.dtype,
    head_idx: int,
    t0: float,
    steps: int,
    eta: float,
    lam_bn: float,
    lam_anat: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor | None, torch.Tensor | None]:
    """Run RF-TTA over target batches and return (y_true, y_prob, sample_x_tgt, sample_x_hat)."""
    probs_all, labels_all = [], []
    sample_tgt, sample_hat = None, None
    target_dtype = dtype if device.type == "tpu" else torch.float32

    for b_idx, (x_u8, y) in enumerate(batches):
        x_tgt = x_u8.to(device=device, dtype=target_dtype) * (1.0 / 127.5) - 1.0
        x_hat = rf_tta_step(
            rf_model=rf_model,
            classifier=classifier,
            x_tgt=x_tgt,
            bn_layers=bn_layers,
            t0=t0,
            steps=steps,
            eta=eta,
            lam_bn=lam_bn,
            lam_anat=lam_anat,
            dtype=dtype,
            device=device,
            seed=seed + b_idx,
        )
        with torch.no_grad():
            with autocast_context(device, dtype):
                logits = classifier(x_hat)[:, head_idx : head_idx + 1]
            probs_all.append(torch.sigmoid(logits.float()).cpu().numpy())
            labels_all.append(y.cpu().numpy())
        if sample_tgt is None:
            n_vis = min(8, x_tgt.shape[0])
            sample_tgt = x_tgt[:n_vis].float().cpu()
            sample_hat = x_hat[:n_vis].float().cpu()

    return (
        np.concatenate(labels_all, axis=0),
        np.concatenate(probs_all, axis=0),
        sample_tgt,
        sample_hat,
    )


def _save_counterfactual_grid(x_tgt: torch.Tensor, x_hat: torch.Tensor, out_path: Path) -> None:
    vis_tgt = (x_tgt.clamp(-1.0, 1.0) + 1.0) * 0.5
    vis_hat = (x_hat.clamp(-1.0, 1.0) + 1.0) * 0.5
    vis_diff = ((x_hat - x_tgt).abs() * 3.0).clamp(0.0, 1.0)
    grid = torch.cat([vis_tgt, vis_hat, vis_diff], dim=0)
    save_image(grid, out_path, nrow=x_tgt.shape[0])


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)
    dtype = get_dtype(args.dtype, device)
    target_dtype = dtype if device.type == "tpu" else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        image_size = 64
        rf_model = TimeUNet(in_channels=1, base_channels=16, num_classes=0).to(device=device, dtype=target_dtype).eval()
        classifier = build_classifier("densenet121", num_classes=14, in_channels=1).to(device=device, dtype=target_dtype).eval()
    else:
        rf_ckpt = torch.load(args.rf_checkpoint, map_location="cpu", weights_only=True)
        rf_args = rf_ckpt.get("args", {})
        image_size = int(rf_args.get("image_size", 64))
        rf_model = TimeUNet(
            in_channels=int(rf_args.get("in_channels", 1)),
            base_channels=int(rf_args.get("base_channels", 64)),
            num_classes=int(rf_args.get("num_classes", 0)),
        )
        rf_model.load_state_dict(rf_ckpt["ema_state_dict"])
        rf_model = rf_model.to(device=device, dtype=target_dtype).eval()

        cls_ckpt = torch.load(args.cls_checkpoint, map_location="cpu", weights_only=True)
        classifier = build_classifier(
            cls_ckpt.get("arch", "densenet121"),
            num_classes=int(cls_ckpt.get("num_classes", 14)),
            in_channels=1,
        )
        classifier.load_state_dict(cls_ckpt["model_state_dict"])
        classifier = classifier.to(device=device, dtype=target_dtype).eval()

    rf_eval = maybe_compile(rf_model, device, args.compile)
    bn_layers = select_bn_layers(classifier, scope=args.bn_scope)
    print(
        f"Running RF-TTA on device={device}, dtype={dtype}, compile={args.compile}, "
        f"bn_scope={args.bn_scope} ({len(bn_layers)} BN layers)",
        flush=True,
    )

    val_batches = _load_pneumonia_batches("val", args.data_dir, image_size, args.batch_size, args.synthetic)
    test_batches = _load_pneumonia_batches("test", args.data_dir, image_size, args.batch_size, args.synthetic)

    results: dict = {"device": str(device), "dtype": str(dtype), "bn_layers": len(bn_layers), "methods": {}}

    def _record(name: str, yt: np.ndarray, yp: np.ndarray, elapsed_s: float) -> dict:
        m = compute_binary_metrics(yt, yp, threshold=0.5)
        m["time_s"] = round(elapsed_s, 3)
        results["methods"][name] = m
        print(
            f"[{name:24s}] AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | "
            f"Acc={m['acc']:.4f} | F1={m['f1']:.4f} | time={elapsed_s:.2f}s",
            flush=True,
        )
        return m

    # 1. No Adapt.
    t0_s = time.perf_counter()
    yt, yp = predict_no_adapt(classifier, test_batches, device, target_dtype, CHESTMNIST_PNEUMONIA_IDX)
    sync_device(device)
    _record("no_adapt_test", yt, yp, time.perf_counter() - t0_s)

    # 2. BN-Adapt (AdaBN)
    t0_s = time.perf_counter()
    yt, yp = predict_bn_adapt(classifier, test_batches, device, target_dtype, CHESTMNIST_PNEUMONIA_IDX)
    sync_device(device)
    _record("bn_adapt_test", yt, yp, time.perf_counter() - t0_s)

    # 3. TENT
    t0_s = time.perf_counter()
    yt, yp = predict_tent(classifier, test_batches, device, target_dtype, CHESTMNIST_PNEUMONIA_IDX)
    sync_device(device)
    _record("tent_test", yt, yp, time.perf_counter() - t0_s)

    # 4. RF-TTA (Unconditional, mid t0)
    mid_t0 = args.t0_grid[len(args.t0_grid) // 2]
    t0_s = time.perf_counter()
    yt, yp, _, _ = evaluate_rf_tta(
        rf_eval, classifier, test_batches, bn_layers, device, dtype, CHESTMNIST_PNEUMONIA_IDX,
        t0=mid_t0, steps=args.steps, eta=0.0, lam_bn=0.0, lam_anat=0.0, seed=args.seed,
    )
    sync_device(device)
    _record(f"rf_uncond_t0_{mid_t0}_test", yt, yp, time.perf_counter() - t0_s)

    # 5. Val tuning for Guided RF-TTA (+L_BN + L_anat)
    best_val_auroc = -1.0
    best_cfg = (args.t0_grid[0], args.eta_grid[0])
    val_grid = []
    for t0_val in args.t0_grid:
        for eta_val in args.eta_grid:
            t0_s = time.perf_counter()
            yv, pv, _, _ = evaluate_rf_tta(
                rf_eval, classifier, val_batches, bn_layers, device, dtype, CHESTMNIST_PNEUMONIA_IDX,
                t0=t0_val, steps=args.steps, eta=eta_val, lam_bn=args.lam_bn, lam_anat=args.lam_anat, seed=args.seed,
            )
            sync_device(device)
            mv = compute_binary_metrics(yv, pv, threshold=0.5)
            val_grid.append({"t0": t0_val, "eta": eta_val, "val_auroc": mv["auroc"], "val_auprc": mv["auprc"]})
            print(
                f"  [val t0={t0_val:.2f}, eta={eta_val:.2f}] AUROC={mv['auroc']:.4f} | AUPRC={mv['auprc']:.4f}",
                flush=True,
            )
            if not np.isnan(mv["auroc"]) and mv["auroc"] > best_val_auroc:
                best_val_auroc = mv["auroc"]
                best_cfg = (t0_val, eta_val)

    results["val_grid"] = val_grid
    results["best_val_cfg"] = {"t0": best_cfg[0], "eta": best_cfg[1], "val_auroc": best_val_auroc}

    # 6. Evaluate +L_anat only and Best Guided RF-TTA (+L_BN + L_anat) on test
    t0_s = time.perf_counter()
    yt, yp, _, _ = evaluate_rf_tta(
        rf_eval, classifier, test_batches, bn_layers, device, dtype, CHESTMNIST_PNEUMONIA_IDX,
        t0=best_cfg[0], steps=args.steps, eta=best_cfg[1], lam_bn=0.0, lam_anat=args.lam_anat, seed=args.seed,
    )
    sync_device(device)
    _record("rf_anat_only_test", yt, yp, time.perf_counter() - t0_s)

    t0_s = time.perf_counter()
    yt, yp, s_tgt, s_hat = evaluate_rf_tta(
        rf_eval, classifier, test_batches, bn_layers, device, dtype, CHESTMNIST_PNEUMONIA_IDX,
        t0=best_cfg[0], steps=args.steps, eta=best_cfg[1], lam_bn=args.lam_bn, lam_anat=args.lam_anat, seed=args.seed,
    )
    sync_device(device)
    _record("rf_guided_best_test", yt, yp, time.perf_counter() - t0_s)

    if s_tgt is not None and s_hat is not None:
        cf_path = out_dir / "counterfactuals.png"
        _save_counterfactual_grid(s_tgt, s_hat, cf_path)
        print(f"Saved counterfactual grid to {cf_path}", flush=True)

    results_path = out_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
