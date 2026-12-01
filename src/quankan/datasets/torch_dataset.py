"""Torch datasets for EEG feature and subject-label batches."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info


class EEGDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


class EEGSubjectDataset(EEGDataset):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        subject_ids: np.ndarray,
        transform=None,
        augmentation_seed: int | None = None,
    ) -> None:
        super().__init__(features, labels)
        self.subject_ids = torch.as_tensor(subject_ids, dtype=torch.long)
        self.transform = transform
        self.augmentation_seed = augmentation_seed
        self._generator = None

    def __getitem__(self, index: int):
        features = self.features[index]
        if self.transform is not None:
            if self.augmentation_seed is None:
                features = self.transform(features)
            else:
                if self._generator is None:
                    worker = get_worker_info()
                    seed = self.augmentation_seed if worker is None else worker.seed
                    self._generator = torch.Generator().manual_seed(seed)
                features = self.transform(features, generator=self._generator)
        return features, self.labels[index], self.subject_ids[index]
