"""Small dense-adjacency models used by the real-data baselines."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def normalize_adjacency(adjacency: Tensor) -> Tensor:
    eye = torch.eye(adjacency.shape[0], device=adjacency.device, dtype=adjacency.dtype)
    a = adjacency + eye
    degree = a.sum(dim=1).clamp_min(1.0)
    inv = degree.rsqrt()
    return inv[:, None] * a * inv[None, :]


class GraphEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        a = normalize_adjacency(adjacency)
        h = torch.relu(a @ self.layer1(x))
        return a @ self.layer2(h)


class GAEModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int):
        super().__init__()
        self.encoder = GraphEncoder(input_dim, hidden_dim, embedding_dim)

    def forward(self, x: Tensor, adjacency: Tensor) -> Tensor:
        return self.encoder(x, adjacency)

    @staticmethod
    def reconstruction_loss(z: Tensor, adjacency: Tensor) -> Tensor:
        target = (adjacency > 0).float()
        logits = z @ z.T
        positive = target.sum().clamp_min(1.0)
        negative = target.numel() - positive
        pos_weight = (negative / positive).clamp_min(1.0)
        return nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


class ReplayClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, num_classes: int):
        super().__init__()
        self.encoder = GraphEncoder(input_dim, hidden_dim, embedding_dim)
        self.head = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: Tensor, adjacency: Tensor) -> tuple[Tensor, Tensor]:
        z = self.encoder(x, adjacency)
        return z, self.head(z)
