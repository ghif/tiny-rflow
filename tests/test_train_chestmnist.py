import subprocess
import sys
from pathlib import Path
from PIL import Image


def test_train_synthetic_1ch_64x64_mps_or_cpu(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cmd = [
        sys.executable,
        "scripts/train.py",
        "--dataset", "chestmnist",
        "--synthetic",
        "--device", "cpu",
        "--in-channels", "1",
        "--image-size", "64",
        "--num-classes", "0",
        "--base-channels", "16",
        "--batch-size", "4",
        "--epochs", "1",
        "--max-steps", "2",
        "--sample-every", "1",
        "--sample-steps", "2",
        "--no-plot",
        "--out-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    sample_path = out_dir / "chestmnist" / "samples_epoch_001.png"
    assert sample_path.exists()
    with Image.open(sample_path) as im:
        # 8x8 grid of 64x64 images -> 512x512 (plus default 2px padding)
        assert im.width > 512 and im.height > 512


def test_build_dataloader_chestmnist_64(tmp_path: Path, monkeypatch) -> None:
    import argparse
    import numpy as np
    import torch
    from medmnist import ChestMNIST
    from medmnist.info import INFO
    from scripts.train import build_dataloader

    # Create a tiny valid chestmnist_64.npz fixture so the test doesn't block on Zenodo
    rng = np.random.default_rng(0)
    np.savez(
        tmp_path / "chestmnist_64.npz",
        train_images=rng.integers(0, 256, size=(16, 64, 64), dtype=np.uint8),
        train_labels=rng.integers(0, 2, size=(16, 14), dtype=np.uint8),
        val_images=rng.integers(0, 256, size=(4, 64, 64), dtype=np.uint8),
        val_labels=rng.integers(0, 2, size=(4, 14), dtype=np.uint8),
        test_images=rng.integers(0, 256, size=(4, 64, 64), dtype=np.uint8),
        test_labels=rng.integers(0, 2, size=(4, 14), dtype=np.uint8),
    )
    monkeypatch.setattr(ChestMNIST, "download", lambda self: None)
    monkeypatch.setitem(INFO["chestmnist"]["n_samples"], "train", 16)

    args = argparse.Namespace(
        synthetic=False,
        latent_path=None,
        dataset="chestmnist",
        data_dir=str(tmp_path),
        in_channels=1,
        image_size=64,
        batch_size=8,
        num_workers=0,
    )
    loader = build_dataloader(args, torch.device("cpu"))
    x, y = next(iter(loader))
    assert x.shape == (8, 1, 64, 64)
    assert x.min() >= -1.0 and x.max() <= 1.0


def test_chestmnist_tpu_config_parses(monkeypatch) -> None:
    from scripts.train import parse_args

    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "configs/chestmnist_tpu.yaml"])
    args = parse_args()
    assert args.dataset == "chestmnist"
    assert args.device == "tpu"
    assert args.compile is True
    assert args.in_channels == 1
    assert args.image_size == 64
    assert args.num_classes == 0
