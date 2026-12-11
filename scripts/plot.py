"""Plot Conditional Rectified Flow training loss and throughput curves from CSV logs."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rflow.plotting import plot_training_curves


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
