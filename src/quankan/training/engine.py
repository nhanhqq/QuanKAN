"""Train one held-out-participant fold."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from ..augmentation import RobustEEGAugment
from ..datasets import EEGDataset, EEGSubjectDataset
from ..datasets.preprocessing import apply_standardizer, fit_standardizer, trim_padding
from ..evaluation.metrics import evaluate
from ..losses import LearnableLossWeights, LossCoefficients, compute_losses
from ..models.network import QuanKAN
from ..models.schedules import adversarial_strength, quantum_warmup
from .rng import seed_everything


def subject_number(subject: str) -> int:
    return int(subject[1:])


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone() for key, value in module.state_dict().items()
    }


def train_fold(
    features: np.ndarray,
    labels: np.ndarray,
    subjects: list[str],
    target_subject: str,
    num_classes: int,
    adjacency: np.ndarray,
    output_dir: Path,
    settings: dict,
    device: torch.device,
) -> dict:
    seed = settings["seed"]
    seed_everything(seed)
    checkpoint_path = output_dir / "checkpoints" / f"{target_subject}.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"checkpoint already exists: {checkpoint_path}")

    target_indices = np.asarray(
        [index for index, subject in enumerate(subjects) if subject == target_subject]
    )
    source_indices = np.asarray(
        [index for index, subject in enumerate(subjects) if subject != target_subject]
    )
    if target_indices.size == 0 or source_indices.size == 0:
        raise ValueError(f"invalid LOSO fold for {target_subject}")

    train_indices, validation_indices = train_test_split(
        source_indices,
        test_size=settings["validation_fraction"],
        stratify=labels[source_indices],
        random_state=seed,
    )
    train_features = trim_padding(features[train_indices])
    feature_mean, feature_std = fit_standardizer(train_features)

    def make_heldout_dataset(indices: np.ndarray) -> EEGDataset:
        partition = trim_padding(features[indices])
        normalized = apply_standardizer(partition, feature_mean, feature_std)
        return EEGDataset(normalized, labels[indices])

    source_subjects = sorted(
        {subjects[index] for index in source_indices}, key=subject_number
    )
    if {subjects[index] for index in train_indices} != set(source_subjects):
        raise ValueError("each source participant must appear in training")
    subject_to_index = {subject: index for index, subject in enumerate(source_subjects)}
    train_subject_ids = np.asarray(
        [subject_to_index[subjects[index]] for index in train_indices], dtype=np.int64
    )

    augmenter = RobustEEGAugment(
        noise_std=settings["noise_std"],
        gain=settings["gain_jitter"],
        channel_drop=settings["channel_drop"],
        time_mask=settings["time_mask"],
        band_drop_probability=settings["band_drop"],
        apply_probability=settings["augmentation_probability"],
    )
    train_dataset = EEGSubjectDataset(
        apply_standardizer(train_features, feature_mean, feature_std),
        labels[train_indices],
        train_subject_ids,
        transform=augmenter,
        augmentation_seed=seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=settings["workers"],
    )
    validation_loader = DataLoader(
        make_heldout_dataset(validation_indices),
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["workers"],
    )

    model = QuanKAN(
        adjacency=torch.as_tensor(adjacency),
        num_classes=num_classes,
        num_subjects=len(source_subjects),
        quantum_device=settings["quantum_device"],
        spatial_tokens=settings["spatial_tokens"],
        embedding_dim=settings["embedding_dim"],
    ).to(device)
    loss_weights = LearnableLossWeights(
        LossCoefficients(**settings["loss_weight_initialization"])
    ).to(device)

    backbone_parameters = (
        list(model.encoder.parameters())
        + list(model.embedding_normalization.parameters())
        + list(model.embedding_projection.parameters())
    )
    head_parameters = (
        list(model.classical_classifier.parameters())
        + list(model.hybrid_classifier.parameters())
        + list(model.subject_classifier.parameters())
        + list(loss_weights.parameters())
    )
    quantum_parameters = (
        list(model.quantum_branch.parameters())
        + list(model.quantum_projection.parameters())
        + [model.quantum_scale]
        + list(model.quantum_auxiliary_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": settings["backbone_lr"]},
            {"params": head_parameters, "lr": settings["head_lr"]},
            {"params": model.frontend.parameters(), "lr": settings["frontend_lr"]},
            {"params": quantum_parameters, "lr": settings["head_lr"]},
        ],
        weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=settings["epochs"],
        eta_min=settings["minimum_lr"],
    )

    best_accuracy = -1.0
    best_epoch = 0
    best_model_state = None
    best_loss_state = None
    best_quantum_strength = 0.0
    for epoch in range(settings["epochs"]):
        model.train()
        loss_weights.train()
        quantum_strength = quantum_warmup(epoch, settings["epochs"])
        for batch, targets, subject_ids in train_loader:
            batch = batch.to(device)
            targets = targets.to(device)
            subject_ids = subject_ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                batch,
                adversarial_coefficient=adversarial_strength(epoch, settings["epochs"]),
                quantum_strength=quantum_strength,
            )
            loss, _ = compute_losses(
                outputs, targets, subject_ids, num_classes, loss_weights
            )
            loss.backward()
            optimizer.step()
        scheduler.step()

        validation = evaluate(
            model, validation_loader, device, quantum_strength=quantum_strength
        )
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
            best_loss_state = copy.deepcopy(loss_weights.state_dict())
            best_quantum_strength = quantum_strength

        if (epoch + 1) % 10 == 0 or epoch + 1 == settings["epochs"]:
            print(
                f"{target_subject}: epoch {epoch + 1}/{settings['epochs']}, "
                f"validation accuracy {validation['accuracy']:.4f}",
                flush=True,
            )

    if best_model_state is None or best_loss_state is None:
        raise RuntimeError("source validation did not select a checkpoint")
    model.load_state_dict(best_model_state)
    loss_weights.load_state_dict(best_loss_state)
    test_loader = DataLoader(
        make_heldout_dataset(target_indices),
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["workers"],
    )
    test = evaluate(model, test_loader, device, quantum_strength=best_quantum_strength)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": _cpu_state_dict(model),
            "loss_weights": _cpu_state_dict(loss_weights),
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "epoch": best_epoch,
            "seed": seed,
            "target_subject": target_subject,
            "quantum_strength": best_quantum_strength,
            "settings": settings,
        },
        checkpoint_path,
    )
    return {
        "target_subject": target_subject,
        "seed": seed,
        "best_epoch": best_epoch,
        "validation_accuracy": best_accuracy,
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "test_trials": test["samples"],
    }
