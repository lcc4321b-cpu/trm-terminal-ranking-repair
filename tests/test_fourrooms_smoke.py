from __future__ import annotations

import numpy as np

from scripts.analysis.run_visual_fourrooms_trm_benchmark import (
    FourRoomsMaze,
    frozen_latents,
    pair_features,
)


def test_alternating_rooms_has_valid_shortest_path() -> None:
    maze = FourRoomsMaze(size=15, kind="alternating_rooms")
    left = next(i for i in range(len(maze.cells)) if maze.room(i) == "left")
    right = next(i for i in range(len(maze.cells)) if maze.room(i) == "right")
    actions = maze.shortest_actions(left, right)
    rollout = maze.rollout(left, np.asarray(actions, dtype=np.int64))
    assert rollout[-1] == right
    assert maze.dist[left, right] == len(actions)


def test_frozen_latents_and_pair_features_are_consistent() -> None:
    maze = FourRoomsMaze(size=15, kind="fourrooms")
    z = frozen_latents(maze)
    feats = pair_features(z[:3], z[3:6])
    assert z.ndim == 2
    assert feats.shape == (3, z.shape[1] * 4)
