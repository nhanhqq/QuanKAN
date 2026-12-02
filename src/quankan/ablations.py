"""Controlled variants for the components, backbone, circuit, interface and auxiliary losses."""

DISABLED_LOSSES = {
    "no-feature-enhancer": {"frontend"},
    "no-spectral-enhancement": {"frontend"},
    "no-quantum-branch": {"quantum"},
    "no-subject-loss": {"subject"},
    "no-supcon-loss": {"supcon"},
    "no-prototype-loss": {"prototype"},
    "no-quantum-loss": {"quantum"},
}

VARIANTS = (
    "full",
    "no-feature-enhancer",
    "no-spectral-enhancement",
    "no-graph-smoothing",
    "no-temporal-filter",
    "no-quantum-branch",
    "no-second-gat",
    "no-position",
    "mean-spatial",
    "mean-temporal",
    "no-entanglement",
    "no-trainable-rotations",
    "z-only",
    "no-entropy-gate",
    "fixed-quantum-scale",
    "linear-quantum-input",
    "linear-quantum-output",
    "no-subject-loss",
    "no-supcon-loss",
    "no-prototype-loss",
    "no-quantum-loss",
    "mlp-final-head",
    "classical-residual",
    "quantum-only-head",
)
