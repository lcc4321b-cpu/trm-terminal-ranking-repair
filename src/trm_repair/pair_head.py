from __future__ import annotations

import numpy as np
import torch
from torch import nn


class PairDistanceHead(nn.Module):
    """Small positive pairwise score head used by TRM selectors."""

    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def pair_features(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cat([a, b, a - b, torch.abs(a - b)], dim=-1)


def pair_features_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return np.concatenate([a, b, a - b, np.abs(a - b)], axis=-1).astype(np.float32)


def standardize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return (x - x.mean(dim=dim, keepdim=True)) / x.std(dim=dim, keepdim=True).clamp_min(1e-6)
