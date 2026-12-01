"""Leakage-safe source-training-fold feature standardization."""

from __future__ import annotations

import numpy as np


def standardize_from_source(
    features: np.ndarray, source_indices: np.ndarray
) -> tuple[np.ndarray, list[float], list[float]]:
    means, standard_deviations = fit_standardizer(features[source_indices])
    return (
        apply_standardizer(features, means, standard_deviations),
        means,
        standard_deviations,
    )


def trim_padding(features: np.ndarray) -> np.ndarray:
    """Set the time dimension using only trials in this partition."""
    valid = np.any(features != 0, axis=(2, 3))
    if not valid.any(axis=1).all():
        raise ValueError("each trial must contain at least one nonzero window")
    return features[:, : np.flatnonzero(valid.any(axis=0))[-1] + 1]


def _valid_windows(features: np.ndarray) -> np.ndarray:
    if features.ndim != 4 or not np.isfinite(features).all():
        raise ValueError("features must be finite [trials,time,electrodes,bands]")
    return np.any(features != 0, axis=(2, 3))


def fit_standardizer(features: np.ndarray) -> tuple[list[float], list[float]]:
    valid = _valid_windows(features)
    if not valid.any():
        raise ValueError("source training trials contain no valid windows")
    values = features[valid].reshape(-1, features.shape[-1])
    return values.mean(axis=0, dtype=np.float64).tolist(), (
        values.std(axis=0, dtype=np.float64).clip(min=1e-4).tolist()
    )


def apply_standardizer(
    features: np.ndarray, means: list[float], standard_deviations: list[float]
) -> np.ndarray:
    valid = _valid_windows(features)
    output = features.copy()
    output[valid] = (features[valid] - means) / standard_deviations
    return output
