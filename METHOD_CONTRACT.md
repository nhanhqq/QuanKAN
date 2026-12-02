# Manuscript implementation

QuanKAN consumes precomputed EEG features and classifies complete stimulus trials. The repository provides the full model, source-only training and selection, and held-out evaluation.

## Equation-to-code map

| Manuscript section | Implemented operation | Source |
| --- | --- | --- |
| Architecture Overview | `[B,T,62,5]`, shared latent 192 | `models/network.py` |
| Feature Enhancer | All-zero mask, electrode mean, valid-window population statistics, MA3, periodic Hann16, centered zero-padded STFT, hop4, log power, sample-band normalization | `models/feature_enhancer.py::SpectralContextEncoder` |
| Feature Enhancer | Specified five MobileNetV3 blocks, 1x1 projection followed directly by GAP, context64 | `models/feature_enhancer.py::SpectralContextEncoder` |
| Feature Enhancer | Bounded gains/shift; depthwise kernel5 and pointwise band mixing; sigmoid temporal scale initialized0.05; signed graph residual; final validity mask | `models/feature_enhancer.py::FeatureEnhancer` |
| Graph Encoder | Two attention layers with fixed log-affinity bias; raw learned queries against LN electrode features; original values; 16x32 tokens; LN512 + Linear512→256 | `models/graph_encoder.py` |
| Graph Encoder | Sinusoidal positions; 256→96→96→256 temporal blocks, kernels3/5, zero final BN scale; attention pooling; LN256 + Linear256→192 + GELU | `models/graph_encoder.py`, `models/network.py` |
| Cross-Subject Regularization | Source-only subject classes; GRL slope10/max0.10; outer-log SupCon temperature0.07; eligible minibatch prototypes and ordered-pair hinge margin0.20 | `models/adversarial.py`, `models/schedules.py`, `losses.py` |
| KAN-Based Adaptive Readout | SiLU base plus eight cubic spline bases; independent base, spline and edge-scale parameters; uniform extended grid | `models/kan.py` |
| Quantum Residual | Detached latent; compression192→64→32; KAN angles; RY/RZ/Rot per qubit; alternating ring CNOTs; ordered Z/X/ZZ readout; KAN12→32; residual32→192 and auxiliary32→C | `models/network.py`, `models/quantum.py` |
| Quantum Fusion | Detached entropy, exponent1.5, bounded alpha0.25, warm-up10–30%, independent final KAN | `models/network.py`, `models/schedules.py` |
| Optimization Objective | Unsmoothened batch-mean CE, raw auxiliary MSE against onehot minus detached probabilities, six learnable nonnegative auxiliary coefficients | `losses.py` |
| Experimental Setup | One fixed seed for the manuscript protocol; S−1 source subjects; source validation; training-only normalization/augmentation; one target evaluation; mean and population SD across held-out subjects | `training/contract.py`, `training/engine.py`, `training/loso.py` |

## Training and evaluation

- The manuscript protocol uses one fixed seed across LOSO folds. Each fold holds out every session of one participant. An emotion-stratified 80/20 split of the source trials provides training and validation, with all source subjects represented in training.
- Per-band normalization is fitted on valid training windows. Padding extent is set separately for each partition. Augmentation applies only to training, with probability 0.85 by default.
- The six auxiliary coefficients are learned as `max(raw_lambda, 0)`. Their initial values are 0.20 (classical), 0.25 (feature enhancer), 0.20 (subject), 0.08 (contrastive), 0.05 (prototype), and 0.15 (quantum). They use the head AdamW settings. The emotion loss has coefficient one.
- The earliest checkpoint with maximum source validation accuracy is selected. Test inference uses its model weights and quantum warm-up value. The target partition is prepared after selection.
- The full model uses 62 electrodes, five bands, 16 spatial tokens, a 256-dimensional temporal representation, and a shared 192-dimensional embedding. The two spatial attention layers use eight heads and the same fixed affinity matrix as the Feature Enhancer.
- The quantum branch runs on PennyLane's CPU state-vector backend. If the classical model is placed on CUDA, intermediate tensors cross devices with autograd preserved.
- The runner reports accuracy and macro F1 per held-out subject and mean and population SD across subjects. For optional multiple-seed runs, scores are averaged within each subject first.

## Artifacts

Each fold saves the configuration, selected epoch, model and loss weights, normalization statistics, and a separate NPZ with train, validation, and test indices and target predictions. Completed runs produce a dataset summary. The paired comparison command checks input fingerprints, training settings, and saved partitions before computing statistics. Supported ablations are listed by `quankan-train --help`.

`quankan-size` counts stored model parameters, the emotion inference subset, and six trainable loss coefficients.
