"""Unit and smoke tests for PneumoniaMNIST baseline classifier and evaluation script."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from rflow.classifier import build_classifier, compute_binary_metrics, compute_multilabel_auroc


class TestPneumoniaBaseline(unittest.TestCase):
    def test_build_classifier_shapes(self) -> None:
        x = torch.randn(4, 1, 64, 64)
        for arch in ("resnet18", "densenet121"):
            for num_classes in (1, 14):
                model = build_classifier(arch, num_classes=num_classes, in_channels=1)
                out = model(x)
                self.assertEqual(out.shape, (4, num_classes))

    def test_compute_metrics(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
        self.assertAlmostEqual(m["auroc"], 1.0)
        self.assertAlmostEqual(m["auprc"], 1.0)
        self.assertAlmostEqual(m["acc"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)
        self.assertAlmostEqual(m["sensitivity"], 1.0)
        self.assertAlmostEqual(m["specificity"], 1.0)

        yt_ml = np.array([[0, 1], [1, 0], [0, 0], [1, 1]])
        yp_ml = np.array([[0.1, 0.9], [0.8, 0.2], [0.2, 0.1], [0.9, 0.8]])
        ml = compute_multilabel_auroc(yt_ml, yp_ml)
        self.assertAlmostEqual(ml["mean_auroc"], 1.0)

    def test_eval_script_synthetic_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("in-domain", "zero-shot"):
                out_dir = Path(tmp) / mode
                cmd = [
                    sys.executable,
                    "scripts/eval_pneumonia_baseline.py",
                    "--mode", mode,
                    "--arch", "resnet18",
                    "--device", "cpu",
                    "--synthetic",
                    "--epochs", "1",
                    "--max-steps", "2",
                    "--batch-size", "8",
                    "--out-dir", str(out_dir),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertTrue((out_dir / "ckpt_classifier.pt").exists())
                self.assertTrue((out_dir / "results.json").exists())
                payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
                self.assertEqual(payload["mode"], mode)
                self.assertIn("pneumoniamnist_test_thr05", payload)


if __name__ == "__main__":
    unittest.main()
