"""Unit and smoke tests for ChestMNIST -> PneumoniaMNIST Rectified Flow TTA."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from rflow.classifier import build_classifier
from rflow.model import TimeUNet
from rflow.tta import compute_bn_discrepancy, high_freq_l2, rf_tta_step, select_bn_layers


class TestPneumoniaTTA(unittest.TestCase):
    def test_high_freq_l2_and_bn_discrepancy(self) -> None:
        x = torch.randn(4, 1, 64, 64)
        self.assertAlmostEqual(float(high_freq_l2(x, x)), 0.0, places=6)
        self.assertGreater(float(high_freq_l2(x, x + 0.5 * torch.randn_like(x))), 0.0)

        cls = build_classifier("densenet121", num_classes=14, in_channels=1).eval()
        bns = select_bn_layers(cls, scope="early")
        self.assertGreater(len(bns), 0)
        loss_bn = compute_bn_discrepancy(cls, x, bns)
        self.assertTrue(torch.isfinite(loss_bn))

    def test_rf_tta_step_preserves_shape_and_range(self) -> None:
        rf = TimeUNet(in_channels=1, base_channels=16, num_classes=0).eval()
        cls = build_classifier("densenet121", num_classes=14, in_channels=1).eval()
        bns = select_bn_layers(cls, scope="early")
        x_tgt = torch.randn(2, 1, 64, 64).clamp(-1.0, 1.0)
        x_out = rf_tta_step(rf, cls, x_tgt, bns, t0=0.75, steps=2, eta=0.5, lam_bn=1.0, lam_anat=1.0)
        self.assertEqual(x_out.shape, x_tgt.shape)
        self.assertGreaterEqual(float(x_out.min()), -1.0)
        self.assertLessEqual(float(x_out.max()), 1.0)

    def test_eval_tta_synthetic_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tta_smoke"
            cmd = [
                sys.executable,
                "scripts/eval_pneumonia_tta.py",
                "--device", "cpu",
                "--synthetic",
                "--batch-size", "4",
                "--steps", "2",
                "--t0-grid", "0.75",
                "--eta-grid", "0.5",
                "--out-dir", str(out_dir),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertTrue((out_dir / "results.json").exists())
            self.assertTrue((out_dir / "counterfactuals.png").exists())
            payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            for k in ("no_adapt_test", "bn_adapt_test", "tent_test", "rf_guided_best_test"):
                self.assertIn(k, payload["methods"])


if __name__ == "__main__":
    unittest.main()
