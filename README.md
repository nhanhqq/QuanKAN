# QuanKAN: Spectrum-Conditioned Feature Enhancement for Cross-Subject EEG Emotion Recognition

<i>
  Official code repository for the manuscript
  <b>"QuanKAN: Spectrum-Conditioned Feature Enhancement for Cross-Subject EEG Emotion Recognition"</b>, submitted to
  <a href="https://www.sciencedirect.com/journal/information-fusion">Information Fusion</a>.
</i>

> Please press ⭐ button and/or cite our paper if you find this repository helpful.

<p align="center">
  <img src="https://img.shields.io/github/stars/nhanhqq/QuanKAN" alt="GitHub stars">
  <img src="https://img.shields.io/github/forks/nhanhqq/QuanKAN" alt="GitHub forks">
  <img src="https://img.shields.io/github/watchers/nhanhqq/QuanKAN" alt="GitHub watchers">
</p>

<div align="center">

[![python](https://img.shields.io/badge/-Python_3.10+-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![pytorch](https://img.shields.io/badge/PyTorch_2.11.0-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![pennylane](https://img.shields.io/badge/PennyLane_0.42.3-yellow?logo=pennylane&logoColor=black)](https://pennylane.ai/)
[![license](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="https://img.shields.io/badge/Last%20updated%20on-12.06.2026-brightgreen?style=for-the-badge" alt="Last updated">
  <img src="https://img.shields.io/badge/Written%20by-Quang%20Nhan%20Hoang-pink?style=for-the-badge" alt="Author">
</p>

<div align="center">

[**Abstract**](#abstract) •
[**Overview**](#overview) •
[**Core Contributions**](#core-contributions) •
[**Repository Structure**](#repository-structure) •
[**Datasets**](#datasets) •
[**Installation**](#installation) •
[**Usage**](#usage) •
[**Results**](#results) •
[**Citation**](#citation) •
[**Contact**](#contact)

</div>

---

## Abstract

> Cross-subject electroencephalogram (EEG) emotion recognition remains challenging because individual differences in baseline activity, spatial topographies, and temporal dynamics obscure shared affective cues. We propose **QuanKAN**, a three-stage intra-modal fusion framework integrating spectral, spatial, temporal, and residual representations of each EEG trial. First, a **Feature Enhancer** extracts short-time spectral context from precomputed differential entropy (DE) trajectories to modulate electrode and band features before adding temporal-filtering and graph-smoothing residuals. Second, a **prior-guided spatiotemporal encoder** combines a fixed electrode-affinity prior with multi-head graph attention, learned spatial token pooling, and residual temporal convolution, while source-only adversarial, contrastive, and prototype losses regularize the shared embedding. Third, an **entropy-gated hybrid classifier** fuses a Kolmogorov–Arnold Network (KAN)-mapped residual from a simulated four-qubit circuit with the classical representation via predictive entropy and a bounded learned scale. Under strict source-only trial-level leave-one-subject-out (LOSO) evaluation, QuanKAN achieves mean accuracies of **87.41%**, **78.43%**, **86.81%**, and **73.81%** on SEED, SEED IV, SEED V, and SEED VII, respectively. Ablations confirm spectrum-conditioned input enhancement as the primary contributor, reducing accuracy by 16.45–34.73 percentage points when removed.
>
> *Keywords: EEG emotion recognition, Cross-subject learning, Information fusion, Graph neural networks, Kolmogorov–Arnold networks, Hybrid quantum–classical learning.*

---

## Overview

<p align="center">
  <img src="assets/overall.png" width="950" alt="QuanKAN Architecture Overview">
</p>

Overview of **QuanKAN**, integrating (1–6) spectrum-conditioned Feature Enhancement, prior-guided Spatio-Temporal Encoding, and entropy-gated hybrid KAN–quantum classification, together with (A–E) source-only prototype, supervised contrastive, domain-adversarial, spectral-context, and quantum-residual auxiliary objectives.

---

## Core Contributions

1. **Spectrum-Conditioned Input Fusion:** Short-time spectral context extracted via STFT and a lightweight MobileNetV3 encoder generates bounded electrode- and band-specific gains plus an additive context shift, followed by parallel temporal-filtering and graph-smoothing residuals.
2. **Prior-Guided Spatiotemporal Encoding:** Two multi-head dense graph attention layers leverage a fixed 62-electrode geometric/predefined affinity prior before learned 16-token spatial pooling, residual temporal convolutions, and temporal attention pooling, regularized with source-only domain-adversarial, supervised contrastive, and cross-subject prototype losses.
3. **Entropy-Gated Quantum–Classical Residual Fusion:** Separate cubic B-spline KAN interfaces map a gradient-detached embedding into a four-qubit, four-layer data-reuploading quantum circuit (`default.qubit`) and project 12 Pauli observables ($Z_q$, $X_q$, $Z_q Z_{q^+}$) back into a feature residual weighted by classical predictive entropy, a bounded learned fusion scale, and linear warm-up.

---

## Repository Structure

```text
QuanKAN/
├── assets/
│   └── overall.png                     # Overall architecture diagram
├── src/
│   └── quankan/
│       ├── __init__.py                 # Top-level package export (QuanKAN)
│       ├── augmentation.py             # RobustEEGAugment (gain, noise, channel/time/band masking)
│       ├── losses.py                   # LearnableLossWeights, SupCon, prototype, and total objective
│       ├── datasets/
│       │   ├── graph.py                # Fixed 62-electrode affinity matrix construction
│       │   ├── loaders.py              # SEED, SEED IV, SEED V, and SEED VII trial loaders
│       │   ├── preprocessing.py        # Leakage-free source-train standardization and trimming
│       │   └── torch_dataset.py        # PyTorch Dataset wrappers with reproducible augmentation RNG
│       ├── evaluation/
│       │   └── metrics.py              # Trial-level accuracy and macro-F1 evaluation
│       ├── models/
│       │   ├── adversarial.py          # Gradient reversal layer (GRL)
│       │   ├── feature_enhancer.py     # SpectralContextEncoder (STFT + MobileNetV3) & FeatureEnhancer
│       │   ├── graph_encoder.py        # DenseGraphAttention, LearnedSpatialPooling, TemporalConvBlock
│       │   ├── kan.py                  # Cubic B-spline KANLinear operator
│       │   ├── network.py              # Full QuanKAN three-stage architecture
│       │   ├── quantum.py              # Four-qubit data-reuploading QuantumBranch (PennyLane)
│       │   └── schedules.py            # Adversarial GRL and quantum warm-up schedules
│       ├── resources/
│       │   ├── channel_62_pos.locs     # 62-channel electrode polar coordinates
│       │   └── paper.json              # Fixed paper hyperparameters and training protocol
│       └── training/
│           ├── cli.py                  # `quankan-train` CLI entry point
│           ├── engine.py               # Single-fold leakage-free training and checkpoint selection
│           ├── loso.py                 # Leave-one-subject-out cross-validation runner
│           └── rng.py                  # Deterministic RNG seeding helper
├── tests/
│   └── test_quankan.py                 # Architecture, gradient-flow, loader, and LOSO verification tests
├── LICENSE                             # MIT License
├── pyproject.toml                      # Package metadata and pinned dependencies
├── requirements.txt                    # Pinned pip requirements
└── README.md
```

---

## Datasets

Experiments are conducted on four EEG-only trial-level benchmarks from the [BCMI Laboratory (Shanghai Jiao Tong University)](https://bcmi.sjtu.edu.cn/home/seed/). Each dataset requires accepting the official BCMI license agreement prior to download.

| Dataset | Subjects | Sessions | Classes | Trials / Session | Total Trials | Feature Type | Expected Subdirectory |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **SEED** | 15 | 3 | 3 | 15 | 675 | DE-LDS | `ExtractedFeatures_1s/` |
| **SEED IV** | 15 | 3 | 4 | 24 | 1,080 | DE-LDS | `1/`, `2/`, `3/` |
| **SEED V** | 16 | 3 | 5 | 15 | 720 | EEG DE | `EEG_DE_features/` |
| **SEED VII** | 20 | 4 | 7 | 20 | 1,600 | DE-LDS | `EEG_features/` |

> **Security Note for SEED V:** Official SEED V `.npz` archives store pickled dictionaries. Pass `--trust-seedv-archive` only when loading a verified official archive from BCMI.

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/nhanhqq/QuanKAN.git
cd QuanKAN
```

### Option 1: Using `venv` + `pip`

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Alternatively, install pinned dependencies directly via `requirements.txt`:

```bash
pip install -r requirements.txt
pip install --no-deps -e .
```

### Option 2: Using `uv`

```bash
uv venv --python 3.10
uv pip install -e .
```

---

## Usage

### Leave-One-Subject-Out (LOSO) Training

Run the complete paper protocol (fixed seed `42`, `300` epochs, batch size `32`, source-only 80/20 stratified validation, held-out participant evaluation) via the installed CLI:

```bash
# SEED
quankan-train --dataset seed --data-root /path/to/SEED

# SEED IV
quankan-train --dataset seediv --data-root /path/to/SEED_IV

# SEED V (official BCMI archive)
quankan-train --dataset seedv --data-root /path/to/SEED_V --trust-seedv-archive

# SEED VII
quankan-train --dataset seedvii --data-root /path/to/SEED_VII
```

Optional flags:
- `--output-dir outputs`: Base directory for fold checkpoints (`checkpoints/P*.pt`), per-fold metrics (`folds.json`), and participant-level summary (`summary.json`).
- `--device cuda`: Explicit PyTorch device (defaults to `cuda` when available, otherwise `cpu`).

All paper hyperparameters are stored in [`src/quankan/resources/paper.json`](src/quankan/resources/paper.json).

### Programmatic Model Usage

```python
from importlib.resources import files

import torch
from quankan import QuanKAN
from quankan.datasets import electrode_adjacency

locs = files("quankan").joinpath("resources", "channel_62_pos.locs")
adjacency = electrode_adjacency(str(locs))

model = QuanKAN(adjacency, num_classes=4, num_subjects=14)
eeg_trials = torch.randn(4, 32, 62, 5)  # [batch, time, 62 electrodes, 5 bands]
outputs = model(eeg_trials)
logits = outputs["emotion_logits"]  # [4, 4]
```

### Running Verification Tests

```bash
python -m pip install -e ".[dev]"
pytest -v
```

---

## Results

Trial-level source-only LOSO performance (mean ± population SD across held-out participants, nominal 95% Student-$t$ intervals, and exact parameter counts):

| Dataset | Held-Out Subjects | Accuracy (%) | Macro F1 (%) | 95% CI Accuracy (%) | Stored Params | Inference Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SEED** | 15 | 87.41 ± 6.05 | 87.12 ± 6.64 | [83.94, 90.88] | 468,661 | 465,665 |
| **SEED IV** | 15 | 78.43 ± 4.48 | 78.12 ± 4.67 | [75.86, 81.00] | 472,599 | 469,505 |
| **SEED V** | 16 | 86.81 ± 3.72 | 86.60 ± 3.95 | [84.76, 88.86] | 476,730 | 473,345 |
| **SEED VII** | 20 | 73.81 ± 4.58 | 73.16 ± 4.91 | [71.61, 76.01] | 485,378 | 481,025 |

---

## Citation

If you use this codebase or reference **QuanKAN** in your research, please consider citing our manuscript:

```bibtex
@article{hoang2026quankan,
  title={QuanKAN: Spectrum-Conditioned Feature Enhancement for Cross-Subject EEG Emotion Recognition},
  author={Hoang, Quang Nhan and Dang, Duc Ngoc Minh},
  journal={Information Fusion (Submitted)},
  year={2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

---

## Contact

For questions or inquiries, please contact the authors at **AiTA Lab, Faculty of Information Technology, FPT University, Ho Chi Minh City, Vietnam**:

- **Quang Nhan Hoang:** [nhanhqse204283@fpt.edu.vn](mailto:nhanhqse204283@fpt.edu.vn) · GitHub: [https://github.com/nhanhqq](https://github.com/nhanhqq)
- **Duc Ngoc Minh Dang** *(Corresponding Author)*: [ducdnm2@fe.edu.vn](mailto:ducdnm2@fe.edu.vn)
