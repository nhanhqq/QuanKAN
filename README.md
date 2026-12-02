# QuanKAN

## Install

```sh
python -m pip install -e .
```

## Forward pass

```python
import torch
from quankan import QuanKAN

# Replace the identity with the electrode affinity matrix for your dataset.
model = QuanKAN(torch.eye(62), num_classes=3, num_subjects=14).eval()
eeg = torch.randn(2, 64, 62, 5)  # batch, time, electrodes, bands

with torch.inference_mode():
    logits = model(eeg, return_auxiliary=False)["emotion_logits"]
```

## Train with LOSO

```sh
quankan-train --dataset seediv --data-root /path/to/seediv
```

The default is the manuscript's single random seed, 42. `--seeds` accepts explicit
seeds for additional runs. Choose `seed`, `seediv`, `seedv`, or `seedvii`. The data
root should contain the following:

| Dataset | Required subdirectories |
| --- | --- |
| SEED | `ExtractedFeatures_1s/` |
| SEED IV | `1/`, `2/`, `3/` |
| SEED V | `EEG_DE_features/` |
| SEED VII | `EEG_features/` |

For SEED V, use `--trust-seedv-archive` with the verified official archive. For ablations and configuration overrides, see `quankan-train --help`. Checkpoints and fold summaries are saved under `outputs/` by default.
