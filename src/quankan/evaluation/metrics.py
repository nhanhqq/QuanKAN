"""Metrics computed from a completed validation or held-out evaluation pass."""

from __future__ import annotations

from time import perf_counter

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from ..models.network import QuanKAN


def evaluate(
    model: QuanKAN,
    loader: DataLoader,
    device: torch.device,
    quantum_strength: float = 1.0,
) -> dict:
    model.eval()
    labels, predictions = [], []
    inference_seconds = 0.0
    with torch.no_grad():
        for features, targets in loader:
            started = perf_counter()
            outputs = model(
                features.to(device),
                quantum_strength=quantum_strength,
                return_auxiliary=False,
            )
            batch_predictions = outputs["emotion_logits"].argmax(dim=1).cpu().tolist()
            inference_seconds += perf_counter() - started
            labels.extend(targets.tolist())
            predictions.extend(batch_predictions)
    if not labels:
        raise ValueError("cannot evaluate an empty validation/test loader")
    classes = list(range(model.num_classes))
    return {
        "inference_seconds": inference_seconds,
        "trials_per_second": len(labels) / inference_seconds,
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=classes
        ).tolist(),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "samples": len(labels),
        "labels": labels,
        "predictions": predictions,
    }
