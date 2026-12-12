"""Generate benchmark bar chart and animated CIFAR-10 GIFs for article.md."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "images"
DEFAULT_GCS_CIFAR10_DIR = "gs://rectified-flow/checkpoints/cifar10_tpu/cifar10"
DEFAULT_WORK_DIR = ROOT / "outputs" / "benchmark_visuals"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_mps_vs_tpu_chart(out_path: Path) -> None:
    """Create a 2-panel grouped bar chart comparing Apple Silicon MPS vs. Cloud TPU."""
    datasets = ["MNIST\n(20 epochs)", "SVHN\n(30 epochs)"]
    mps_time_min = [55.74, 110.16]
    tpu_time_min = [2.94, 5.17]

    mps_sps = [359.0, 333.3]
    tpu_sps = [10260.5, 8832.0]

    x = np.arange(len(datasets))
    width = 0.34

    fig, (ax_time, ax_sps) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    # Panel 1: Total Training Time (minutes, lower is better)
    bars_mps_t = ax_time.bar(
        x - width / 2, mps_time_min, width, label="Apple Silicon (MPS)", color="#4C78A8"
    )
    bars_tpu_t = ax_time.bar(
        x + width / 2, tpu_time_min, width, label="Cloud TPU (torch_tpu + compile)", color="#F58518"
    )
    ax_time.set_ylabel("Total Training Time (minutes)")
    ax_time.set_title("Wall-Clock Training Time (Lower is Better)")
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(datasets)
    ax_time.set_ylim(0, 128)
    ax_time.grid(axis="y", alpha=0.3)
    ax_time.legend(loc="upper left", frameon=True)

    for idx, bar in enumerate(bars_mps_t):
        h = bar.get_height()
        ax_time.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.0,
            f"{h:.2f}m",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#2C4A6E",
        )
    for idx, bar in enumerate(bars_tpu_t):
        h = bar.get_height()
        speedup = mps_time_min[idx] / tpu_time_min[idx]
        ax_time.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.0,
            f"{h:.2f}m\n({speedup:.1f}× faster)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#B25808",
        )

    # Panel 2: Steady-State Throughput (samples/sec, higher is better)
    bars_mps_s = ax_sps.bar(
        x - width / 2, mps_sps, width, label="Apple Silicon (MPS)", color="#4C78A8"
    )
    bars_tpu_s = ax_sps.bar(
        x + width / 2, tpu_sps, width, label="Cloud TPU (torch_tpu + compile)", color="#F58518"
    )
    ax_sps.set_ylabel("Steady-State Throughput (samples / sec)")
    ax_sps.set_title("Steady-State Training Throughput (Higher is Better)")
    ax_sps.set_xticks(x)
    ax_sps.set_xticklabels(datasets)
    ax_sps.set_ylim(0, 12200)
    ax_sps.grid(axis="y", alpha=0.3)
    ax_sps.legend(loc="upper right", frameon=True)

    for idx, bar in enumerate(bars_mps_s):
        h = bar.get_height()
        ax_sps.text(
            bar.get_x() + bar.get_width() / 2,
            h + 180,
            f"{h:,.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#2C4A6E",
        )
    for idx, bar in enumerate(bars_tpu_s):
        h = bar.get_height()
        ratio = tpu_sps[idx] / mps_sps[idx]
        ax_sps.text(
            bar.get_x() + bar.get_width() / 2,
            h + 180,
            f"{h:,.1f}\n({ratio:.1f}×)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#B25808",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def _add_header_banner(img: Image.Image, text: str, banner_h: int = 44) -> Image.Image:
    """Prepend a crisp dark header banner above an upscaled grid image."""
    w, h = img.size
    canvas = Image.new("RGB", (w, h + banner_h), color=(24, 26, 32))
    canvas.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(20)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(((w - tw) // 2, (banner_h - th) // 2 - 2), text, fill=(245, 247, 250), font=font)
    return canvas


def download_cifar10_epochs(dest: Path, gcs_dir: str = DEFAULT_GCS_CIFAR10_DIR) -> list[tuple[int, Path]]:
    """Download samples_epoch_*.png from GCS into work dir and return sorted (epoch, path)."""
    dest.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest.glob("samples_epoch_*.png"))
    if len(existing) < 21:
        subprocess.run(
            ["gcloud", "storage", "cp", f"{gcs_dir}/samples_epoch_*.png", str(dest)],
            check=True,
        )
        existing = sorted(dest.glob("samples_epoch_*.png"))

    frames: list[tuple[int, Path]] = []
    for p in existing:
        ep = int(p.stem.split("_")[-1])
        frames.append((ep, p))
    frames.sort(key=lambda item: item[0])
    return frames


def build_cifar10_epoch_gif(epoch_files: list[tuple[int, Path]], out_path: Path) -> None:
    """Create animated GIF of CIFAR-10 1-RF samples across epochs 1..100."""
    frames: list[Image.Image] = []
    durations: list[int] = []
    for idx, (ep, path) in enumerate(epoch_files):
        im = Image.open(path).convert("RGB")
        im_up = im.resize((im.width * 2, im.height * 2), Image.Resampling.NEAREST)
        frames.append(_add_header_banner(im_up, f"CIFAR-10 1-RF — Epoch {ep:3d} / 100", banner_h=44))
        durations.append(1500 if idx == len(epoch_files) - 1 else 450)

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path} ({len(frames)} frames, size={frames[0].size})")


def build_cifar10_nfe_gif(
    src_grid: Path,
    out_path: Path,
    title_prefix: str,
    rows_per_frame: int = 1,
) -> None:
    """Slice an NFE grid into a synchronized GIF, grouping image rows per frame."""
    steps = [1, 4, 10, 25, 50]
    grid = Image.open(src_grid).convert("RGB")
    # torchvision make_grid with nrow=10, padding=2 on 32x32 images -> width=342, height=172
    pad = 2
    cell = 32
    frames: list[Image.Image] = []
    if rows_per_frame < 1:
        raise ValueError("rows_per_frame must be a positive integer")
    for row_idx, nfe in enumerate(steps):
        y0 = row_idx * rows_per_frame * (cell + pad)
        crop_height = rows_per_frame * cell + (rows_per_frame + 1) * pad
        y1 = min(grid.height, y0 + crop_height)
        if y0 >= grid.height or y1 - y0 < rows_per_frame * cell:
            raise ValueError(
                f"Grid {src_grid} does not contain {rows_per_frame} rows for each of 5 NFE frames"
            )
        row_group = grid.crop((0, y0, grid.width, y1))
        row_up = row_group.resize((row_group.width * 2, row_group.height * 2), Image.Resampling.NEAREST)
        frames.append(_add_header_banner(row_up, f"{title_prefix} — {nfe} Euler Step{'s' if nfe > 1 else ''}", banner_h=44))

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=1100,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path} ({len(frames)} frames, size={frames[0].size})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate benchmark chart and CIFAR-10 GIFs for article.md")
    p.add_argument("--gcs-dir", type=str, default=DEFAULT_GCS_CIFAR10_DIR)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    build_mps_vs_tpu_chart(IMAGES_DIR / "mps_vs_tpu_benchmark.png")
    epoch_files = download_cifar10_epochs(args.work_dir, gcs_dir=args.gcs_dir)
    build_cifar10_epoch_gif(epoch_files, IMAGES_DIR / "cifar10_tpu_epochs.gif")
    build_cifar10_nfe_gif(
        IMAGES_DIR / "cifar10_tpu_1rf_nfe.png",
        IMAGES_DIR / "cifar10_tpu_1rf_nfe.gif",
        "CIFAR-10 1-RF",
    )
    build_cifar10_nfe_gif(
        IMAGES_DIR / "cifar10_tpu_2rf_nfe.png",
        IMAGES_DIR / "cifar10_tpu_2rf_nfe.gif",
        "CIFAR-10 2-RF Reflow",
    )


if __name__ == "__main__":
    main()
