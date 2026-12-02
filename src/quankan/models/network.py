"""Paper-aligned QuanKAN network composition."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..ablations import VARIANTS
from .adversarial import grad_reverse
from .feature_enhancer import FeatureEnhancer
from .graph_encoder import SpatioTemporalGraphEncoder
from .kan import KANLinear
from .quantum import QuantumBranch


class ClassicalResidualBranch(nn.Module):
    """Parameter-matched classical replacement for the four-qubit branch."""

    def __init__(self, embedding_dim: int = 192, hidden_dim: int = 127) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


def _matched_mlp_width(embedding_dim: int, num_classes: int) -> int:
    kan_parameters = embedding_dim * num_classes * 10
    return max(
        1,
        round((kan_parameters - num_classes) / (embedding_dim + 1 + num_classes)),
    )


class QuanKAN(nn.Module):
    def __init__(
        self,
        adjacency: Tensor,
        num_classes: int,
        num_subjects: int,
        num_nodes: int = 62,
        bands: int = 5,
        quantum_device: str = "default.qubit",
        spatial_tokens: int = 16,
        embedding_dim: int = 192,
        variant: str = "full",
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if (num_nodes, bands, spatial_tokens, embedding_dim) != (62, 5, 16, 192):
            raise ValueError(
                "the manuscript requires 62 electrodes, 5 bands, "
                "16 spatial tokens and a 192-dimensional shared latent"
            )
        if num_subjects < 1:
            raise ValueError("num_subjects must count the source subjects in this fold")
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.num_classes = num_classes
        self.frontend = FeatureEnhancer(adjacency, num_nodes, bands, num_classes)
        self.encoder = SpatioTemporalGraphEncoder(
            num_nodes, bands, spatial_tokens=spatial_tokens
        )
        self.embedding_dim = embedding_dim
        self.embedding_normalization = nn.LayerNorm(256)
        self.embedding_projection = nn.Linear(256, embedding_dim)
        self.classical_dropout = nn.Dropout(0.20)
        self.classical_classifier = KANLinear(embedding_dim, num_classes)
        if variant == "classical-residual":
            self.classical_residual_branch = ClassicalResidualBranch(embedding_dim)
        else:
            self.quantum_branch = QuantumBranch(embedding_dim, quantum_device, variant)
        self.quantum_projection = nn.Linear(32, embedding_dim)
        nn.init.normal_(self.quantum_projection.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.quantum_projection.bias)
        self.quantum_scale = nn.Parameter(torch.zeros(()))
        self.quantum_auxiliary_head = nn.Linear(32, num_classes)
        nn.init.zeros_(self.quantum_auxiliary_head.weight)
        nn.init.zeros_(self.quantum_auxiliary_head.bias)
        if variant == "quantum-only-head":
            self.quantum_only_classifier = KANLinear(32, num_classes)
        elif variant == "mlp-final-head":
            hidden_dim = _matched_mlp_width(embedding_dim, num_classes)
            self.hybrid_classifier = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.hybrid_classifier = KANLinear(embedding_dim, num_classes)
        self.subject_classifier = nn.Linear(embedding_dim, num_subjects)

    def forward(
        self,
        x: Tensor,
        adversarial_coefficient: float = 0.0,
        quantum_strength: float = 1.0,
        return_auxiliary: bool = True,
    ) -> dict[str, Tensor]:
        variant = self.variant
        enhanced, frontend_logits = x, None
        if variant != "no-feature-enhancer":
            enhanced, frontend_logits = self.frontend(x, variant, return_auxiliary)
        affinity = self.frontend.adjacency
        # Fall back to self attention for an isolated electrode.
        affinity = affinity + torch.diag((affinity.sum(dim=1) == 0).to(affinity.dtype))
        temporal = self.encoder(enhanced, affinity.log(), variant)
        embedding = F.gelu(
            self.embedding_projection(self.embedding_normalization(temporal))
        )
        classical_feature = self.classical_dropout(embedding)
        outputs = {"embedding": embedding}
        if return_auxiliary or variant != "no-quantum-branch":
            classical_logits = self.classical_classifier(classical_feature)
            outputs["classical_logits"] = classical_logits

        hybrid_feature = classical_feature
        if variant != "no-quantum-branch":
            is_classical_residual = variant == "classical-residual"
            quantum_feature = (
                self.classical_residual_branch(embedding.detach())
                if is_classical_residual
                else self.quantum_branch(embedding.detach())
            )
            probabilities = F.softmax(classical_logits.detach(), dim=-1)
            entropy = -(probabilities * torch.log(probabilities + 1e-8)).sum(
                dim=-1, keepdim=True
            ) / math.log(self.num_classes)
            gate = entropy.clamp(0.0, 1.0).pow(1.5)
            if variant == "no-entropy-gate":
                gate = torch.ones_like(gate)
            alpha = (
                0.125
                if variant == "fixed-quantum-scale"
                else 0.25 * torch.sigmoid(self.quantum_scale)
            ) * quantum_strength
            hybrid_feature = classical_feature + gate * alpha * self.quantum_projection(
                quantum_feature
            )
            outputs.update(gate=gate, normalized_entropy=entropy)
            outputs[
                "residual_feature" if is_classical_residual else "quantum_feature"
            ] = quantum_feature
            if return_auxiliary and variant != "no-quantum-loss":
                auxiliary_logits = self.quantum_auxiliary_head(quantum_feature)
                outputs["residual_auxiliary_logits"] = auxiliary_logits
                if not is_classical_residual:
                    outputs["quantum_auxiliary_logits"] = auxiliary_logits

        outputs["emotion_logits"] = (
            self.quantum_only_classifier(quantum_feature)
            if variant == "quantum-only-head"
            else self.hybrid_classifier(hybrid_feature)
        )
        if frontend_logits is not None:
            outputs["frontend_logits"] = frontend_logits
        if return_auxiliary and variant != "no-subject-loss":
            outputs["subject_logits"] = self.subject_classifier(
                grad_reverse(embedding, adversarial_coefficient)
            )
        return outputs
