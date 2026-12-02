"""Command line for the paper's single-seed LOSO training protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .loso import run_loso

PACKAGE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PACKAGE_DIR / "resources" / "paper.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train QuanKAN with trial-level LOSO.")
    parser.add_argument(
        "--dataset", choices=("seed", "seediv", "seedv", "seedvii"), required=True
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--device", help="PyTorch device; defaults to CUDA when available"
    )
    parser.add_argument(
        "--trust-seedv-archive",
        action="store_true",
        help="Allow pickle decoding for a verified official SEED-V archive.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.settings = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    args.locs_path = str(PACKAGE_DIR / "resources" / "channel_62_pos.locs")
    summary = run_loso(args)
    print(
        f"{summary['dataset']} LOSO: "
        f"accuracy {summary['accuracy_mean']:.4f} "
        f"± {summary['accuracy_population_sd']:.4f}; "
        f"macro-F1 {summary['macro_f1_mean']:.4f} "
        f"± {summary['macro_f1_population_sd']:.4f}"
    )


if __name__ == "__main__":
    main()
