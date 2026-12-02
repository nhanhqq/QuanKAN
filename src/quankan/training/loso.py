"""Dataset-level strict leave-one-subject-out orchestration."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from ..datasets import electrode_adjacency, load_dataset
from ..evaluation.statistics import student_t_mean_ci
from .contract import SUBJECT_COUNTS, TRIALS_PER_SUBJECT, validate_settings
from .engine import _subject_number, train_fold


def run_loso(args: argparse.Namespace) -> dict:
    validate_settings(args)
    features, labels, subjects, num_classes = load_dataset(
        args.dataset,
        args.data_root,
        tuple(args.sessions),
        trust_seedv_archive=args.trust_seedv_archive,
    )
    adjacency = electrode_adjacency(args.locs_path)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    output_dir = Path(args.output_dir) / args.dataset
    if args.variant != "full":
        output_dir /= args.variant
    if output_dir.exists() and (
        any((output_dir / "checkpoints").rglob("seed_*.pt"))
        or (output_dir / "fold_results.json").exists()
        or (output_dir / "summary.json").exists()
    ):
        raise FileExistsError(
            f"use a new output directory; completed artifacts exist in {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_results = []
    target_subjects = sorted(set(subjects), key=_subject_number)
    if len(target_subjects) != SUBJECT_COUNTS[args.dataset]:
        raise ValueError(
            f"{args.dataset} requires {SUBJECT_COUNTS[args.dataset]} subjects; "
            f"loaded {len(target_subjects)}"
        )
    counts = Counter(subjects)
    if set(counts.values()) != {TRIALS_PER_SUBJECT[args.dataset]}:
        raise ValueError(
            f"unexpected trials per subject for {args.dataset}: {dict(counts)}"
        )
    fingerprint = sha256()
    for array in (features, labels, adjacency):
        fingerprint.update(repr((array.shape, array.dtype.str)).encode())
        fingerprint.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    fingerprint.update(json.dumps(subjects).encode())

    for target_subject in target_subjects:
        for seed in args.seeds:
            result = train_fold(
                features=features,
                labels=labels,
                subjects=subjects,
                target_subject=target_subject,
                num_classes=num_classes,
                adjacency=adjacency,
                seed=seed,
                output_dir=output_dir,
                args=args,
                device=device,
            )
            fold_results.append(result)
            print(json.dumps(result, sort_keys=True))
            with (output_dir / "fold_results.json").open("w", encoding="utf-8") as file:
                json.dump(fold_results, file, indent=2)

    subject_results = []
    for target_subject in target_subjects:
        seed_results = [
            result
            for result in fold_results
            if result["target_subject"] == target_subject
        ]
        subject_results.append(
            {
                "target_subject": target_subject,
                "accuracy": float(
                    np.mean([result["accuracy"] for result in seed_results])
                ),
                "macro_f1": float(
                    np.mean([result["macro_f1"] for result in seed_results])
                ),
            }
        )
    summary = {
        "protocol": "leave-one-subject-out; source-subject validation; held-out test once",
        "dataset": args.dataset,
        "variant": args.variant,
        "input_sha256": fingerprint.hexdigest(),
        "trial_counts_by_subject": dict(counts),
        "subjects": subject_results,
        "accuracy_mean": float(np.mean([item["accuracy"] for item in subject_results])),
        "accuracy_sd": float(np.std([item["accuracy"] for item in subject_results])),
        "macro_f1_mean": float(np.mean([item["macro_f1"] for item in subject_results])),
        "macro_f1_sd": float(np.std([item["macro_f1"] for item in subject_results])),
        "accuracy_ci95": student_t_mean_ci(
            [item["accuracy"] for item in subject_results]
        ),
        "macro_f1_ci95": student_t_mean_ci(
            [item["macro_f1"] for item in subject_results]
        ),
        "confusion_matrix": np.sum(
            [np.asarray(result["confusion_matrix"]) for result in fold_results],
            axis=0,
        ).tolist(),
        "seeds": args.seeds,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary
