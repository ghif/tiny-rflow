"""Download and verify SVHN or MNIST dataset in the target data directory."""

import argparse
from pathlib import Path

from torchvision import datasets, transforms


def prepare_svhn(data_dir: Path, splits: list[str]) -> None:
    """Ensure SVHN splits exist in data_dir, downloading only if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tf = transforms.ToTensor()
    for split in splits:
        expected_file = data_dir / f"{split}_32x32.mat"
        already_exists = expected_file.exists()
        status = "found" if already_exists else "downloading"
        print(f"[SVHN:{split}] {status} in {data_dir} ...", flush=True)
        ds = datasets.SVHN(root=str(data_dir), split=split, download=not already_exists, transform=tf)
        img, label = ds[0]
        print(
            f"[SVHN:{split}] ready | samples={len(ds)} | shape={tuple(img.shape)} | sample_label={label}",
            flush=True,
        )


def prepare_mnist(data_dir: Path, splits: list[str]) -> None:
    """Ensure MNIST splits exist in data_dir, downloading only if missing, and verify 3x32x32 transform."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tf = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])
    raw_dir = data_dir / "MNIST" / "raw"
    for split in splits:
        if split == "extra":
            continue
        is_train = split == "train"
        expected_file = raw_dir / ("train-images-idx3-ubyte" if is_train else "t10k-images-idx3-ubyte")
        already_exists = expected_file.exists()
        status = "found" if already_exists else "downloading"
        print(f"[MNIST:{split}] {status} in {data_dir} ...", flush=True)
        ds = datasets.MNIST(root=str(data_dir), train=is_train, download=not already_exists, transform=tf)
        img, label = ds[0]
        print(
            f"[MNIST:{split}] ready | samples={len(ds)} | shape={tuple(img.shape)} | sample_label={label}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare SVHN or MNIST dataset")
    p.add_argument("--dataset", choices=["svhn", "mnist"], default="svhn")
    p.add_argument("--data-dir", type=str, default="/Users/mghifary/Work/Code/AI/data")
    p.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test", "extra"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == "svhn":
        prepare_svhn(Path(args.data_dir), args.splits)
    else:
        prepare_mnist(Path(args.data_dir), args.splits)


if __name__ == "__main__":
    main()
