# QuanKAN

QuanKAN processes precomputed EEG differential-entropy trials with a spectrum-conditioned Feature Enhancer, a spatiotemporal graph encoder, classical and quantum KAN heads, and entropy-gated residual fusion.

## Install

```sh
python -m pip install -e .
```

## Train

```sh
quankan-train --dataset seediv --data-root /path/to/seediv
```

Choose `seed`, `seediv`, `seedv`, or `seedvii`. The runner uses the paper settings in `src/quankan/resources/paper.json`: seed 42, 300 epochs, batch size 32, and source-only validation within each held-out-participant LOSO fold. It saves the selected checkpoint for each fold and the fold results and participant-level mean ± population SD in `outputs/<dataset>/`.

Expected data subdirectories:

| Dataset | Subdirectories |
| --- | --- |
| SEED | `ExtractedFeatures_1s/` |
| SEED IV | `1/`, `2/`, `3/` |
| SEED V | `EEG_DE_features/` |
| SEED VII | `EEG_features/` |

SEED V archives contain pickled data. Use `--trust-seedv-archive` only with the verified official archive.

## Model

```python
from importlib.resources import files

import torch
from quankan import QuanKAN
from quankan.datasets import electrode_adjacency

locs = files("quankan").joinpath("resources", "channel_62_pos.locs")
adjacency = electrode_adjacency(str(locs))
model = QuanKAN(adjacency, num_classes=4, num_subjects=14)
logits = model(eeg_trials)["emotion_logits"]
```

Input trials have shape `[batch, time, 62 electrodes, 5 bands]`. `adjacency` is the electrode-affinity matrix built from the bundled `channel_62_pos.locs` file.
