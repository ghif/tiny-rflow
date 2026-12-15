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
