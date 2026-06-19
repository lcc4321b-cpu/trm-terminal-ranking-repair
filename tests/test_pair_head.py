from __future__ import annotations

import numpy as np
import torch

from trm_repair import PairDistanceHead, pair_features, pair_features_np, standardize


def test_pair_features_shape_and_values() -> None:
    a = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([[3.0, -1.0]])
    feats = pair_features(a, b)
    assert feats.shape == (1, 8)
    assert torch.allclose(feats[0, 4:6], torch.tensor([-2.0, 3.0]))
    assert torch.allclose(feats[0, 6:8], torch.tensor([2.0, 3.0]))


def test_numpy_pair_features_matches_width() -> None:
    a = np.zeros((5, 3), dtype=np.float32)
    b = np.ones((5, 3), dtype=np.float32)
    feats = pair_features_np(a, b)
    assert feats.shape == (5, 12)
    assert feats.dtype == np.float32


def test_pair_distance_head_outputs_positive_scores() -> None:
    head = PairDistanceHead(input_dim=12, hidden_dim=16)
    scores = head(torch.randn(7, 12))
    assert scores.shape == (7,)
    assert bool(torch.all(scores >= 0.0))


def test_standardize_keeps_shape() -> None:
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    z = standardize(x, dim=1)
    assert z.shape == x.shape
    assert torch.allclose(z.mean(dim=1), torch.zeros(3), atol=1e-6)
