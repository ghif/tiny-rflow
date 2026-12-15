"""Download and verify SVHN, MNIST, or CIFAR-10 dataset in the target data directory."""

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


def prepare_cifar10(data_dir: Path, splits: list[str]) -> None:
    """Ensure CIFAR-10 splits exist in data_dir, downloading only if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tf = transforms.ToTensor()
    batch_dir = data_dir / "cifar-10-batches-py"
    for split in splits:
        if split == "extra":
            continue
        is_train = split == "train"
        expected_file = batch_dir / ("data_batch_1" if is_train else "test_batch")
        already_exists = expected_file.exists()
        status = "found" if already_exists else "downloading"
        print(f"[CIFAR10:{split}] {status} in {data_dir} ...", flush=True)
        ds = datasets.CIFAR10(root=str(data_dir), train=is_train, download=not already_exists, transform=tf)
        img, label = ds[0]
        print(
            f"[CIFAR10:{split}] ready | samples={len(ds)} | shape={tuple(img.shape)} | sample_label={label}",
            flush=True,
        )


def prepare_chestmnist(data_dir: Path, splits: list[str], image_size: int = 64) -> None:
    """Ensure ChestMNIST npz exists in data_dir, downloading only if missing."""
    from medmnist import ChestMNIST

    data_dir.mkdir(parents=True, exist_ok=True)
    tf = transforms.ToTensor()
    npz_path = data_dir / f"chestmnist_{image_size}.npz"
    already_exists = npz_path.exists()
    for split in splits:
        if split == "extra":
            continue
        status = "found" if already_exists else "downloading"
        print(f"[ChestMNIST:{split}] {status} in {data_dir} ...", flush=True)
        ds = ChestMNIST(
            root=str(data_dir),
            split=split,
            size=image_size,
            download=not already_exists,
            transform=tf,
        )
        already_exists = True
        img, label = ds[0]
        print(
            f"[ChestMNIST:{split}] ready | samples={len(ds)} | shape={tuple(img.shape)} | label_shape={tuple(label.shape)}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare SVHN, MNIST, CIFAR-10, or ChestMNIST dataset")
    p.add_argument("--dataset", choices=["svhn", "mnist", "cifar10", "chestmnist"], default="svhn")
    p.add_argument("--data-dir", type=str, default="./data")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test", "extra"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == "svhn":
        prepare_svhn(Path(args.data_dir), args.splits)
    elif args.dataset == "mnist":
        prepare_mnist(Path(args.data_dir), args.splits)
    elif args.dataset == "chestmnist":
        prepare_chestmnist(Path(args.data_dir), args.splits, image_size=args.image_size)
    else:
        prepare_cifar10(Path(args.data_dir), args.splits)


if __name__ == "__main__":
    main()
