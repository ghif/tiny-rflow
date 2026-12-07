"""Plot Conditional Rectified Flow training loss and throughput curves from CSV logs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_training_curves(
    metrics_csv: Path,
    out_path: Path | None = None,
    step_csv: Path | None = None,
) -> Path:
    """Render a 2-panel training graph (loss & throughput) from metrics CSV files."""
    if not metrics_csv.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_csv}")

    rows = _read_csv(metrics_csv)
    if not rows:
        raise ValueError(f"Metrics file is empty: {metrics_csv}")

    epochs = [int(r["epoch"]) for r in rows]
    losses = [float(r["loss"]) for r in rows]
    sps = [float(r["samples_per_sec"]) for r in rows]
    times = [float(r["time_s"]) for r in rows]

    if step_csv is None:
        candidate = metrics_csv.parent / "step_metrics.csv"
        if candidate.exists():
            step_csv = candidate

    step_rows = _read_csv(step_csv) if step_csv is not None and step_csv.exists() else []

    if out_path is None:
        out_path = metrics_csv.parent / "loss_curve.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    # Panel 1: Training loss
    ax0 = axes[0]
    if step_rows and len(epochs) <= 2:
        steps = [int(r["global_step"]) for r in step_rows]
        step_losses = [float(r["loss"]) for r in step_rows]
        ax0.plot(steps, step_losses, marker="o", markersize=3, linewidth=1.5, label="Step loss")
        ax0.set_xlabel("Global Step")
    else:
        ax0.plot(epochs, losses, marker="o", markersize=4, linewidth=2.0, label="Epoch avg loss")
        ax0.set_xlabel("Epoch")
    best_idx = min(range(len(losses)), key=lambda i: losses[i])
    ax0.set_ylabel("Velocity MSE Loss")
    ax0.set_title(f"Training Loss (best={losses[best_idx]:.5f} @ epoch {epochs[best_idx]})")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    # Panel 2: Throughput & Epoch Time
    ax1 = axes[1]
    ax1.plot(epochs, sps, marker="s", markersize=4, linewidth=2.0, color="tab:green", label="Samples/sec")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Samples / sec", color="tab:green")
    ax1.tick_params(axis="y", labelcolor="tab:green")
    ax1.grid(True, alpha=0.3)

    ax1_r = ax1.twinx()
    ax1_r.plot(epochs, times, marker="^", markersize=4, linewidth=1.5, linestyle="--", color="tab:orange", label="Epoch time (s)")
    ax1_r.set_ylabel("Epoch Time (s)", color="tab:orange")
    ax1_r.tick_params(axis="y", labelcolor="tab:orange")
    ax1.set_title("Training Throughput & Epoch Duration")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot training curves from metrics.csv")
    p.add_argument("--metrics", type=str, required=True, help="Path to metrics.csv")
    p.add_argument("--step-metrics", type=str, default=None, help="Optional path to step_metrics.csv")
    p.add_argument("--out", type=str, default=None, help="Output PNG path (default: <metrics_dir>/loss_curve.png)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = plot_training_curves(
        metrics_csv=Path(args.metrics),
        out_path=Path(args.out) if args.out else None,
        step_csv=Path(args.step_metrics) if args.step_metrics else None,
    )
    print(f"Saved training plot to {out}", flush=True)


if __name__ == "__main__":
    main()
