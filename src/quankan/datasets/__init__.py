"""Dataset loading and trial-level preprocessing."""

from .graph import electrode_adjacency
from .loaders import load_dataset
from .torch_dataset import EEGDataset, EEGSubjectDataset

__all__ = ["EEGDataset", "EEGSubjectDataset", "electrode_adjacency", "load_dataset"]
