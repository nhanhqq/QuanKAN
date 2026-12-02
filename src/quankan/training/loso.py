"""Run single-seed leave-one-subject-out training."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..datasets import electrode_adjacency, load_dataset
from .engine import subject_number, train_fold

SUBJECT_COUNTS = {"seed": 15, "seediv": 15, "seedv": 16, "seedvii": 20}
TRIALS_PER_SUBJECT = {"seed": 45, "seediv": 72, "seedv": 45, "seedvii": 80}


def _summary(dataset: str, folds: list[dict]) -> dict:
    accuracies = np.asarray([fold["test_accuracy"] for fold in folds])
    macro_f1 = np.asarray([fold["test_macro_f1"] for fold in folds])
    return {
        "dataset": dataset,
        "seed": folds[0]["seed"],
        "protocol": "single-seed trial-level LOSO",
        "folds": folds,
        "accuracy_mean": float(accuracies.mean()),
        "accuracy_population_sd": float(accuracies.std()),
        "macro_f1_mean": float(macro_f1.mean()),
        "macro_f1_population_sd": float(macro_f1.std()),
    }


def run_loso(args) -> dict:
    features, labels, subjects, num_classes = load_dataset(
        args.dataset,
        args.data_root,
        trust_seedv_archive=args.trust_seedv_archive,
    )
    adjacency = electrode_adjacency(args.locs_path)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    output_dir = Path(args.output_dir) / args.dataset
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    target_subjects = sorted(set(subjects), key=subject_number)
    if len(target_subjects) != SUBJECT_COUNTS[args.dataset]:
        raise ValueError(
            f"{args.dataset} requires {SUBJECT_COUNTS[args.dataset]} participants; "
            f"loaded {len(target_subjects)}"
        )
    trial_counts = Counter(subjects)
    if set(trial_counts.values()) != {TRIALS_PER_SUBJECT[args.dataset]}:
        raise ValueError(f"unexpected trials per participant: {dict(trial_counts)}")

    folds = []
    for target_subject in target_subjects:
        result = train_fold(
            features=features,
            labels=labels,
            subjects=subjects,
            target_subject=target_subject,
            num_classes=num_classes,
            adjacency=adjacency,
            output_dir=output_dir,
            settings=args.settings,
            device=device,
        )
        folds.append(result)
        with (output_dir / "folds.json").open("w", encoding="utf-8") as file:
            json.dump(folds, file, indent=2)
        print(
            f"{target_subject}: test accuracy {result['test_accuracy']:.4f}, "
            f"macro-F1 {result['test_macro_f1']:.4f}",
            flush=True,
        )

    summary = _summary(args.dataset, folds)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary
