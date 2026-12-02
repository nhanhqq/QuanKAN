"""Count stored parameters of the manuscript architecture, without a forward pass."""

from __future__ import annotations

import json

import torch

from .losses import LearnableLossWeights
from .models.network import QuanKAN
from .training.contract import SUBJECT_COUNTS, runtime_versions


def main() -> None:
    classes = {"seed": 3, "seediv": 4, "seedv": 5, "seedvii": 7}
    rows = []
    objective_parameters = sum(p.numel() for p in LearnableLossWeights().parameters())
    control_variants = ("mlp-final-head", "classical-residual", "quantum-only-head")
    for dataset, subjects in SUBJECT_COUNTS.items():
        model = QuanKAN(torch.eye(62), classes[dataset], subjects - 1)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        auxiliary_heads = (
            model.frontend.aux_classifier,
            model.subject_classifier,
            model.quantum_auxiliary_head,
        )
        auxiliary_parameters = sum(
            p.numel() for head in auxiliary_heads for p in head.parameters()
        )
        rows.append(
            {
                "dataset": dataset,
                "source_subject_classes": subjects - 1,
                "stored_parameters": parameters,
                "emotion_inference_parameters": parameters - auxiliary_parameters,
                "training_objective_parameters": objective_parameters,
                "total_trainable_parameters": parameters + objective_parameters,
                "fp32_weights_mib": parameters * 4 / 1024**2,
                "head_control_variants": {
                    variant: {
                        "stored_parameters": sum(
                            parameter.numel()
                            for parameter in QuanKAN(
                                torch.eye(62),
                                classes[dataset],
                                subjects - 1,
                                variant=variant,
                            ).parameters()
                        ),
                    }
                    for variant in control_variants
                },
            }
        )
    print(
        json.dumps(
            {
                "runtime_versions": runtime_versions(),
                "models": rows,
                "note": "Inference excludes three auxiliary heads and retains the classical gate classifier.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
