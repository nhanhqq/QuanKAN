"""Measure CPU inference on a synthetic SEED-shaped batch in a fresh process."""

from __future__ import annotations

import argparse
import json
import platform
import resource
from time import perf_counter

import numpy as np
import torch

from .datasets import electrode_adjacency
from .models.network import QuanKAN
from .training.cli import DEFAULT_CONFIG
from .training.contract import runtime_versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.threads, args.warmup, args.repeats) < 1:
        parser.error("all arguments must be positive")

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    graph = electrode_adjacency(DEFAULT_CONFIG.with_name("channel_62_pos.locs"))
    model = QuanKAN(torch.from_numpy(graph), num_classes=3, num_subjects=14).eval()
    features = torch.randn(args.batch_size, args.steps, 62, 5)

    with torch.inference_mode():
        for _ in range(args.warmup):
            model(features, return_auxiliary=False)
        times = []
        for _ in range(args.repeats):
            start = perf_counter()
            model(features, return_auxiliary=False)
            times.append(perf_counter() - start)

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Linux":
        peak_rss *= 1024
    print(
        json.dumps(
            {
                "system": platform.platform(),
                "runtime_versions": runtime_versions(),
                "arguments": vars(args),
                "median_batch_ms": 1000 * float(np.median(times)),
                "p95_batch_ms": 1000 * float(np.quantile(times, 0.95)),
                "trials_per_second": args.batch_size / float(np.mean(times)),
                "process_peak_rss_mib": peak_rss / 1024**2,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
