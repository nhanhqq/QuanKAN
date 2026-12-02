"""Accuracy and macro-F1 for validation or held-out evaluation."""

from __future__ import annotations

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from ..models.network import QuanKAN


def evaluate(
    model: QuanKAN,
    loader: DataLoader,
    device: torch.device,
    quantum_strength: float = 1.0,
) -> dict[str, float | int]:
    model.eval()
    labels, predictions = [], []
    with torch.no_grad():
        for features, targets in loader:
            logits = model(
                features.to(device),
                quantum_strength=quantum_strength,
                return_auxiliary=False,
            )["emotion_logits"]
            labels.extend(targets.tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    if not labels:
        raise ValueError("cannot evaluate an empty dataset")
    classes = list(range(model.num_classes))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels, predictions, labels=classes, average="macro", zero_division=0
            )
        ),
        "samples": len(labels),
    }
