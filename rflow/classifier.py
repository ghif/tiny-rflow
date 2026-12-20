"""Lightweight medical image classifiers and evaluation metrics for 1-channel 64x64 radiographs."""

from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score
import torch
import torch.nn as nn
from torchvision import models


def build_classifier(
    arch: str,
    num_classes: int,
    in_channels: int = 1,
    pretrained: bool = False,
) -> nn.Module:
    """Build a ResNet-18 or DenseNet-121 adapted for 1-channel 64x64 radiographs."""
    key = arch.lower()
    if key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if key == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.features.conv0 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.features.pool0 = nn.Identity()
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model

    raise ValueError(f"Unsupported architecture '{arch}'. Choose from: resnet18, densenet121")


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC, accuracy, F1, sensitivity, and specificity."""
    y_true_int = np.asarray(y_true).astype(np.int64).ravel()
    y_prob_f = np.asarray(y_prob).astype(np.float64).ravel()
    y_pred = (y_prob_f >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_true_int)) > 1
    auroc = float(roc_auc_score(y_true_int, y_prob_f)) if has_both_classes else float("nan")
    auprc = float(average_precision_score(y_true_int, y_prob_f)) if has_both_classes else float("nan")
    acc = float(accuracy_score(y_true_int, y_pred))
    f1 = float(f1_score(y_true_int, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true_int, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "acc": acc,
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "threshold": float(threshold),
    }


def compute_multilabel_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute per-class and mean AUROC for multi-label classification."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    per_class = []
    for c in range(y_true_arr.shape[1]):
        if len(np.unique(y_true_arr[:, c])) > 1:
            per_class.append(float(roc_auc_score(y_true_arr[:, c], y_prob_arr[:, c])))
        else:
            per_class.append(float("nan"))
    valid = [v for v in per_class if not np.isnan(v)]
    mean_auroc = float(np.mean(valid)) if valid else float("nan")
    return {"mean_auroc": mean_auroc, "per_class_auroc": per_class}
