"""Subject-level confidence intervals and paired comparisons of audited runs."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import PermutationMethod, t, wilcoxon


def student_t_mean_ci(scores: list[float] | np.ndarray) -> list[float]:
    """Nominal two-sided 95% t interval using subject-level sample variance."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or scores.size < 2 or not np.isfinite(scores).all():
        raise ValueError("at least two finite subject-level scores are required")
    mean = float(scores.mean())
    # Convert the population SD reported descriptively to the sample SD used
    # by Student's t interval: s = sigma_pop * sqrt(n / (n - 1)).
    population_sd = float(scores.std(ddof=0))
    margin = float(
        t.ppf(0.975, scores.size - 1) * population_sd / np.sqrt(scores.size - 1)
    )
    return [mean - margin, mean + margin]


def bootstrap_mean_ci(scores: list[float] | np.ndarray) -> list[float]:
    scores = np.asarray(scores, dtype=float)
    draws = np.random.default_rng(0).choice(scores, size=(10_000, scores.size))
    return np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()


def _read_run(directory: Path) -> tuple[dict, dict]:
    summary = json.loads((directory / "summary.json").read_text())
    results = json.loads((directory / "fold_results.json").read_text())
    by_fold = {(row["target_subject"], row["seed"]): row for row in results}
    expected = set(
        product(
            (item["target_subject"] for item in summary["subjects"]), summary["seeds"]
        )
    )
    if set(by_fold) != expected or len(results) != len(expected):
        raise ValueError(f"incomplete or duplicated folds in {directory}")
    return summary, by_fold


def compare_runs(reference: Path, directories: list[Path]) -> list[dict]:
    full, full_folds = _read_run(reference)
    if full["variant"] != "full":
        raise ValueError("the reference must be the full variant")
    rows = []
    seen = set()
    for directory in directories:
        variant, folds = _read_run(directory)
        name = variant["variant"]
        if name == "full" or name in seen:
            raise ValueError(f"expected distinct ablations; got {name}")
        seen.add(name)
        identity_keys = ("dataset", "protocol", "input_sha256")
        if folds.keys() != full_folds.keys() or any(
            variant[key] != full[key] for key in identity_keys
        ):
            raise ValueError(
                f"dataset inputs or fold/seed combinations differ: {directory}"
            )
        for (subject, seed), row in folds.items():
            excluded = {
                "variant",
                "disabled_losses",
                "stored_parameters",
                "source_authority",
                "loss_weight_provenance",
            }
            first = full_folds[(subject, seed)]["training_settings"]
            second = row["training_settings"]
            if {k: v for k, v in first.items() if k not in excluded} != {
                k: v for k, v in second.items() if k not in excluded
            }:
                raise ValueError(f"training settings differ for {subject}, seed {seed}")
            audit = Path("checkpoints") / subject / f"seed_{seed}_audit.npz"
            with (
                np.load(reference / audit) as left,
                np.load(directory / audit) as right,
            ):
                for field in (
                    "train_indices",
                    "validation_indices",
                    "test_indices",
                    "test_labels",
                ):
                    if not np.array_equal(left[field], right[field]):
                        raise ValueError(f"{field} differs for {subject}, seed {seed}")

        for metric in ("accuracy", "macro_f1"):
            by_subject = {}
            for key, baseline in sorted(full_folds.items()):
                subject, _ = key
                by_subject.setdefault(subject, []).append(
                    baseline[metric] - folds[key][metric]
                )
            differences = np.round(
                [np.mean(values) for values in by_subject.values()], 12
            )
            p_value = (
                wilcoxon(
                    differences,
                    method=PermutationMethod(
                        n_resamples=9_999, rng=np.random.default_rng(0)
                    ),
                ).pvalue
                if np.any(differences)
                else 1.0
            )
            rows.append(
                {
                    "dataset": full["dataset"],
                    "variant": name,
                    "metric": metric,
                    "subjects": len(differences),
                    "mean_full_minus_variant": float(differences.mean()),
                    "difference_ci95": bootstrap_mean_ci(differences),
                    "wilcoxon_p": float(p_value),
                }
            )
    adjusted = 0.0
    for index, row in enumerate(sorted(rows, key=lambda item: item["wilcoxon_p"])):
        adjusted = max(adjusted, min(1.0, (len(rows) - index) * row["wilcoxon_p"]))
        row["holm_p"] = adjusted
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("ablations", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare_runs(args.full, args.ablations), indent=2))
