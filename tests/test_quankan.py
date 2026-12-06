"""Verification tests for the QuanKAN architecture, data pipeline, and LOSO protocol."""

from __future__ import annotations

import json
import pickle
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio
import torch

from quankan import QuanKAN
from quankan.augmentation import RobustEEGAugment
from quankan.datasets import electrode_adjacency, load_dataset
from quankan.datasets.preprocessing import (
    apply_standardizer,
    fit_standardizer,
    trim_padding,
)
from quankan.losses import (
    LearnableLossWeights,
    LossCoefficients,
    compute_losses,
    cross_subject_prototype_loss,
    supervised_contrastive_loss,
)
from quankan.models.adversarial import grad_reverse
from quankan.models.schedules import adversarial_strength, quantum_warmup
from quankan.training.engine import train_fold


def _bundled_adjacency() -> np.ndarray:
    locs = files("quankan").joinpath("resources", "channel_62_pos.locs")
    return electrode_adjacency(str(locs))


def _paper_settings() -> dict:
    config = files("quankan").joinpath("resources", "paper.json")
    return json.loads(config.read_text(encoding="utf-8"))


def test_electrode_adjacency_properties() -> None:
    adjacency = _bundled_adjacency()
    assert adjacency.shape == (62, 62)
    assert adjacency.dtype == np.float32
    assert np.isfinite(adjacency).all()
    assert (adjacency > 0).all()
    assert np.allclose(adjacency, adjacency.T)
    assert np.allclose(np.diag(adjacency), 1.0)


@pytest.mark.parametrize(
    ("num_classes", "num_subjects", "expected_total", "expected_inference"),
    [
        (3, 14, 468_661, 465_665),
        (4, 14, 472_599, 469_505),
        (5, 15, 476_730, 473_345),
        (7, 19, 485_378, 481_025),
    ],
)
def test_parameter_counts_match_manuscript(
    num_classes: int,
    num_subjects: int,
    expected_total: int,
    expected_inference: int,
) -> None:
    model = QuanKAN(
        _bundled_adjacency(), num_classes=num_classes, num_subjects=num_subjects
    )
    total = sum(p.numel() for p in model.parameters())
    aux_only = (
        sum(p.numel() for p in model.frontend.aux_classifier.parameters())
        + sum(p.numel() for p in model.subject_classifier.parameters())
        + sum(p.numel() for p in model.quantum_auxiliary_head.parameters())
    )
    quantum_subnetwork = sum(p.numel() for p in model.quantum_branch.parameters())
    assert total == expected_total
    assert total - aux_only == expected_inference
    assert quantum_subnetwork == 28_944


def test_forward_shapes_and_eval_batch_one() -> None:
    model = QuanKAN(_bundled_adjacency(), num_classes=4, num_subjects=14)
    x = torch.randn(3, 16, 62, 5)
    outputs = model(x, adversarial_coefficient=0.05, quantum_strength=0.5)
    assert outputs["emotion_logits"].shape == (3, 4)
    assert outputs["classical_logits"].shape == (3, 4)
    assert outputs["frontend_logits"].shape == (3, 4)
    assert outputs["quantum_auxiliary_logits"].shape == (3, 4)
    assert outputs["subject_logits"].shape == (3, 14)
    assert outputs["embedding"].shape == (3, 192)
    assert outputs["quantum_feature"].shape == (3, 32)
    assert outputs["gate"].shape == (3, 1)
    assert torch.isfinite(outputs["emotion_logits"]).all()

    model.eval()
    with torch.no_grad():
        single = model(torch.randn(1, 1, 62, 5), return_auxiliary=False)
    assert single["emotion_logits"].shape == (1, 4)
    assert "subject_logits" not in single
    assert "frontend_logits" not in single
    assert "quantum_auxiliary_logits" not in single


def test_sparse_and_isolated_adjacency_backward() -> None:
    adjacency = _bundled_adjacency().copy()
    adjacency[adjacency < 0.5] = 0.0
    adjacency[0, :] = 0.0
    model = QuanKAN(adjacency, num_classes=4, num_subjects=14)
    x = torch.randn(2, 12, 62, 5, requires_grad=True)
    loss = model(x, adversarial_coefficient=0.05, quantum_strength=0.5)[
        "emotion_logits"
    ].sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()


def test_quantum_stopgrad_and_grl_sign() -> None:
    model = QuanKAN(_bundled_adjacency(), num_classes=4, num_subjects=14)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(4, 16, 62, 5)
    target = torch.randn(4, 4)

    # First step moves zero-initialized quantum_auxiliary_head off zero.
    optimizer.zero_grad()
    out = model(x, adversarial_coefficient=0.0, quantum_strength=0.0)
    (out["quantum_auxiliary_logits"] - target).square().mean().backward()
    optimizer.step()

    # Second step confirms quantum_branch trains while encoder gets zero gradient.
    optimizer.zero_grad()
    out = model(x, adversarial_coefficient=0.0, quantum_strength=0.0)
    (out["quantum_auxiliary_logits"] - target).square().mean().backward()
    enc_grads = [
        p.grad.abs().max().item()
        for p in model.encoder.parameters()
        if p.grad is not None
    ]
    q_grads = [
        p.grad.abs().max().item()
        for p in model.quantum_branch.parameters()
        if p.grad is not None
    ]
    assert not enc_grads or max(enc_grads) == 0.0
    assert max(q_grads) > 0.0

    # Verify gradient reversal negates and scales incoming gradients.
    probe = torch.ones(2, 4, requires_grad=True)
    grad_reverse(probe, strength=0.1).sum().backward()
    assert probe.grad is not None
    assert torch.allclose(probe.grad, torch.full_like(probe, -0.1))


def test_losses_and_batch_size_one_safety() -> None:
    emb_single = torch.randn(1, 192, requires_grad=True)
    labels_single = torch.tensor([0])
    subjects_single = torch.tensor([0])

    supcon = supervised_contrastive_loss(emb_single, labels_single)
    proto = cross_subject_prototype_loss(
        emb_single, labels_single, subjects_single, num_classes=4
    )
    assert torch.isfinite(supcon) and supcon.item() == 0.0
    assert torch.isfinite(proto) and proto.item() == 0.0
    (supcon + proto).backward()
    assert emb_single.grad is not None and torch.isfinite(emb_single.grad).all()

    model = QuanKAN(_bundled_adjacency(), num_classes=4, num_subjects=14)
    weights = LearnableLossWeights(LossCoefficients())
    x = torch.randn(6, 16, 62, 5)
    y = torch.tensor([0, 1, 2, 3, 0, 1])
    s = torch.tensor([0, 0, 1, 1, 2, 2])
    total, terms = compute_losses(
        model(x, adversarial_coefficient=0.05, quantum_strength=0.5), y, s, 4, weights
    )
    total.backward()
    assert torch.isfinite(total)
    assert all(torch.isfinite(v) for v in terms.values())


def test_schedules_and_augmentation_padding() -> None:
    assert adversarial_strength(0, 300) == 0.0
    assert 0.0 < adversarial_strength(299, 300) <= 0.10
    assert quantum_warmup(0, 300) == 0.0
    assert quantum_warmup(29, 300) == 0.0
    assert 0.0 < quantum_warmup(60, 300) < 1.0
    assert quantum_warmup(90, 300) == 1.0

    augmenter = RobustEEGAugment(apply_probability=1.0)
    trial = torch.randn(20, 62, 5)
    trial[14:] = 0.0
    augmented = augmenter(trial, generator=torch.Generator().manual_seed(42))
    assert (augmented[14:] == 0.0).all()


def test_leakage_free_preprocessing_preserves_padding() -> None:
    rng = np.random.default_rng(7)
    train = np.zeros((4, 15, 62, 5), dtype=np.float32)
    train[:, :10] = rng.normal(loc=5.0, scale=2.0, size=(4, 10, 62, 5)).astype(
        np.float32
    )
    trimmed = trim_padding(train)
    assert trimmed.shape == (4, 10, 62, 5)

    mean, std = fit_standardizer(trimmed)
    test = np.zeros((2, 12, 62, 5), dtype=np.float32)
    test[:, :8] = rng.normal(loc=5.0, scale=2.0, size=(2, 8, 62, 5)).astype(np.float32)
    normalized = apply_standardizer(trim_padding(test), mean, std)
    assert normalized.shape == (2, 8, 62, 5)
    assert np.isfinite(normalized).all()

    padded_val = np.zeros((2, 10, 62, 5), dtype=np.float32)
    padded_val[0, :6] = 3.0
    padded_val[1, :10] = 4.0
    norm_val = apply_standardizer(padded_val, mean, std)
    assert np.all(norm_val[0, 6:] == 0.0)


def test_loaders_and_dotfile_filtering(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)

    # SEED
    seed_dir = tmp_path / "seed" / "ExtractedFeatures_1s"
    seed_dir.mkdir(parents=True)
    sio.savemat(seed_dir / "label.mat", {"label": np.array([[-1, 0, 1] * 5])})
    (seed_dir / "._1_20131027.mat").write_bytes(b"macos-metadata")
    for sess in ("20131027", "20131030", "20131107"):
        mat = {
            f"de_LDS{k}": rng.normal(size=(62, 10, 5)).astype(np.float32)
            for k in range(1, 16)
        }
        sio.savemat(seed_dir / f"1_{sess}.mat", mat)
    feats, labs, subjs, nc = load_dataset("seed", str(tmp_path / "seed"))
    assert (
        feats.shape == (45, 10, 62, 5)
        and nc == 3
        and len(subjs) == 45
        and set(labs) == {0, 1, 2}
    )

    # SEED V (requires trust flag)
    seedv_dir = tmp_path / "seedv" / "EEG_DE_features"
    seedv_dir.mkdir(parents=True)
    (seedv_dir / "._1_123.npz").write_bytes(b"macos-metadata")
    data_dict = {k: rng.normal(size=(8, 310)).astype(np.float32) for k in range(45)}
    label_dict = {k: np.full((8,), k % 5, dtype=np.int64) for k in range(45)}
    np.savez(
        seedv_dir / "1_123.npz",
        data=np.frombuffer(pickle.dumps(data_dict), dtype=np.uint8),
        label=np.frombuffer(pickle.dumps(label_dict), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="trust-seedv-archive"):
        load_dataset("seedv", str(tmp_path / "seedv"))
    feats_v, labs_v, subjs_v, nc_v = load_dataset(
        "seedv", str(tmp_path / "seedv"), trust_seedv_archive=True
    )
    assert (
        feats_v.shape == (45, 8, 62, 5)
        and nc_v == 5
        and len(subjs_v) == 45
        and set(labs_v) == set(range(5))
    )

    # SEED VII
    seedvii_dir = tmp_path / "seedvii" / "EEG_features"
    seedvii_dir.mkdir(parents=True)
    (seedvii_dir / "._1.mat").write_bytes(b"macos-metadata")
    mat_vii = {
        f"de_LDS_{k}": rng.normal(size=(9, 5, 62)).astype(np.float32)
        for k in range(1, 81)
    }
    sio.savemat(seedvii_dir / "1.mat", mat_vii)
    feats_vii, labs_vii, subjs_vii, nc_vii = load_dataset(
        "seedvii", str(tmp_path / "seedvii")
    )
    assert (
        feats_vii.shape == (80, 9, 62, 5)
        and nc_vii == 7
        and len(subjs_vii) == 80
        and set(labs_vii) == set(range(7))
    )


def test_end_to_end_synthetic_seediv_loso_fold(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    seediv_root = tmp_path / "seediv"
    for sess in (1, 2, 3):
        sdir = seediv_root / str(sess)
        sdir.mkdir(parents=True)
        (sdir / "._1_20160101.mat").write_bytes(b"macos-metadata")
        for subj in (1, 2, 3):
            mat = {
                f"de_LDS{k}": rng.normal(size=(62, 12 + (k % 4), 5)).astype(np.float32)
                for k in range(1, 25)
            }
            sio.savemat(sdir / f"{subj}_20160101.mat", mat)

    feats, labs, subjs, num_classes = load_dataset("seediv", str(seediv_root))
    settings = _paper_settings()
    settings["epochs"] = 2
    settings["batch_size"] = 16

    result = train_fold(
        features=feats,
        labels=labs,
        subjects=subjs,
        target_subject="P1",
        num_classes=num_classes,
        adjacency=_bundled_adjacency(),
        output_dir=tmp_path / "outputs",
        settings=settings,
        device=torch.device("cpu"),
    )
    assert result["target_subject"] == "P1"
    assert result["test_trials"] == 72
    assert 0.0 <= result["test_accuracy"] <= 1.0
    assert 0.0 <= result["test_macro_f1"] <= 1.0
    assert (tmp_path / "outputs" / "checkpoints" / "P1.pt").exists()
