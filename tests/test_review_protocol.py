import json

import numpy as np
import pytest
import torch

from quankan.ablations import DISABLED_LOSSES
from quankan.datasets.preprocessing import fit_standardizer, trim_padding
from quankan.evaluation.statistics import compare_runs
from quankan.losses import LearnableLossWeights, compute_losses
from quankan.models.graph_encoder import DenseGraphAttention
from quankan.models.network import QuanKAN


def test_training_padding_and_scaler_ignore_held_out_trial_length_and_values():
    rng = np.random.default_rng(4)
    source = rng.normal(size=(4, 6, 62, 5)).astype(np.float32)
    short = np.concatenate((source, np.zeros_like(source[:1])), axis=0)
    long = np.pad(short, ((0, 0), (0, 20), (0, 0), (0, 0)))
    long[-1, 6:] = 200
    selected = np.arange(len(source))
    first = trim_padding(short[selected])
    second = trim_padding(long[selected])
    np.testing.assert_array_equal(first, second)
    assert fit_standardizer(first) == fit_standardizer(second)


def test_graph_attention_never_uses_zero_affinity_electrodes():
    attention = DenseGraphAttention(5, 32).eval()
    sample = torch.randn(1, 3, 5)
    changed = sample.clone()
    changed[:, 1:] += 50
    bias = torch.eye(3).log()
    torch.testing.assert_close(
        attention(sample, bias)[:, 0], attention(changed, bias)[:, 0]
    )


@pytest.mark.parametrize(
    "variant,loss,path",
    [
        ("no-feature-enhancer", "frontend", "frontend"),
        ("no-spectral-enhancement", "frontend", "frontend.spectral_context"),
        ("no-quantum-branch", "quantum", "quantum_branch"),
        ("no-subject-loss", "subject", "subject_classifier"),
        ("no-quantum-loss", "quantum", "quantum_auxiliary_head"),
    ],
)
def test_ablation_bypasses_module_and_excludes_its_loss(variant, loss, path):
    torch.set_num_threads(2)
    model = QuanKAN(torch.eye(62), 3, 2, variant=variant).eval()
    weights = LearnableLossWeights()

    def fail(*_):
        pytest.fail(f"bypassed ablation module ran: {path}")

    model.get_submodule(path).register_forward_pre_hook(fail)
    outputs = model(torch.randn(2, 16, 62, 5))
    targets = torch.tensor([0, 1])
    total, terms = compute_losses(
        outputs, targets, targets, 3, weights, DISABLED_LOSSES[variant]
    )
    total.backward()
    assert loss not in terms
    assert weights.values[loss].grad is None


def test_paired_comparison_rejects_mismatched_trial_split(tmp_path):
    full = tmp_path / "full"
    ablation = tmp_path / "ablation"
    for directory, variant, accuracy in (
        (full, "full", 0.9),
        (ablation, "no-position", 0.8),
    ):
        subjects = [{"target_subject": "P1"}, {"target_subject": "P2"}]
        summary = {
            "dataset": "seed",
            "variant": variant,
            "input_sha256": "fixture",
            "protocol": "test",
            "seeds": [1],
            "subjects": subjects,
        }
        rows = []
        for item in subjects:
            subject = item["target_subject"]
            audit = directory / "checkpoints" / subject / "seed_1_audit.npz"
            audit.parent.mkdir(parents=True)
            np.savez(
                audit,
                train_indices=[0],
                validation_indices=[1],
                test_indices=[2],
                test_labels=[0],
            )
            rows.append(
                {
                    **item,
                    "seed": 1,
                    "training_settings": {"variant": variant, "epochs": 300},
                    "accuracy": accuracy,
                    "macro_f1": accuracy,
                }
            )
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "fold_results.json").write_text(json.dumps(rows))

    rows = compare_runs(full, [ablation])
    assert len(rows) == 2 and rows[0]["mean_full_minus_variant"] == pytest.approx(0.1)
    audit = ablation / "checkpoints/P1/seed_1_audit.npz"
    np.savez(
        audit,
        train_indices=[1],
        validation_indices=[0],
        test_indices=[2],
        test_labels=[0],
    )
    with pytest.raises(ValueError, match="train_indices"):
        compare_runs(full, [ablation])


@pytest.mark.parametrize(
    "variant,expected_cnot,expected_rot,expected_meas",
    [
        ("no-entanglement", 0, 16, 12),
        ("no-trainable-rotations", 16, 0, 12),
        ("z-only", 16, 16, 4),
    ],
)
def test_circuit_ablation_removes_only_named_operation_group(
    variant, expected_cnot, expected_rot, expected_meas
):
    import pennylane as qml

    from quankan.models.quantum import QuantumBranch

    branch = QuantumBranch(variant=variant)
    with qml.queuing.AnnotatedQueue() as queue:
        branch.circuit.func(torch.zeros(2, 4, 4, 2), branch.rotation_weights)
    tape = qml.tape.QuantumScript.from_queue(queue)
    assert sum(op.name == "CNOT" for op in tape.operations) == expected_cnot
    assert sum(op.name == "Rot" for op in tape.operations) == expected_rot
    assert len(tape.measurements) == expected_meas
    assert branch(torch.randn(2, 192)).shape == (2, 32)
