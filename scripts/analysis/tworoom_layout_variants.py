#!/usr/bin/env python3
"""Shared TwoRoom layout variants for post-hoc TRM analyses."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
STABLE_WM = REPO_ROOT / "third_party" / "stable-worldmodel"
if str(STABLE_WM) not in sys.path:
    sys.path.insert(0, str(STABLE_WM))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stable_worldmodel.envs.two_room.env import TwoRoomEnv  # noqa: E402
from scripts.analysis.tworoom_topology_labels import TwoRoomGeometry  # noqa: E402


LAYOUT_VARIANTS: dict[str, dict[str, Any]] = {
    "train_default": {
        "wall.axis": 1,
        "wall.thickness": 10,
        "door.number": 1,
        "door.position": [49, 49, 49],
        "door.size": [14, 14, 14],
    },
    "vertical_door88": {
        "wall.axis": 1,
        "wall.thickness": 10,
        "door.number": 1,
        "door.position": [88, 88, 88],
        "door.size": [14, 14, 14],
    },
    "vertical_door150": {
        "wall.axis": 1,
        "wall.thickness": 10,
        "door.number": 1,
        "door.position": [150, 150, 150],
        "door.size": [14, 14, 14],
    },
    "horizontal_door88": {
        "wall.axis": 0,
        "wall.thickness": 10,
        "door.number": 1,
        "door.position": [88, 88, 88],
        "door.size": [14, 14, 14],
    },
}


def available_variants() -> list[str]:
    return list(LAYOUT_VARIANTS)


def variant_init(name_or_json: str) -> dict[str, Any]:
    if name_or_json in LAYOUT_VARIANTS:
        return dict(LAYOUT_VARIANTS[name_or_json])
    value = json.loads(name_or_json)
    if not isinstance(value, dict):
        raise ValueError("layout variant JSON must decode to an object")
    return value


def variant_geometry(name_or_json: str) -> TwoRoomGeometry:
    init = variant_init(name_or_json)
    env = TwoRoomEnv(init_value=init)
    env.reset(seed=0, options={})
    return TwoRoomGeometry.from_env(env)


def render_variant_pixels(
    xy: np.ndarray,
    layout_init: dict[str, Any],
    img_size: int = 224,
    target_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Render HWC uint8 images with the agent at xy under a fixed layout."""
    if img_size != TwoRoomEnv.IMG_SIZE:
        raise ValueError(f"TwoRoom native render size is {TwoRoomEnv.IMG_SIZE}, got {img_size}")
    xy = np.asarray(xy, dtype=np.float32)
    if target_xy is None:
        target_xy = xy
    target_xy = np.asarray(target_xy, dtype=np.float32)
    env = TwoRoomEnv(init_value=layout_init)
    frames = []
    for pos, goal in zip(xy, target_xy, strict=True):
        env.reset(seed=0, options={"state": pos, "target_state": goal})
        frames.append(env.render())
    return np.stack(frames, axis=0)


def vectorized_side(xy: np.ndarray, geom: TwoRoomGeometry) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float32)
    coord = xy[:, 0] if geom.wall_axis == 1 else xy[:, 1]
    door_coord = xy[:, 1] if geom.wall_axis == 1 else xy[:, 0]
    side = np.full(len(xy), "wall", dtype=object)
    if geom.wall_axis == 1:
        side[coord < geom.effective_wall_min] = "left"
        side[coord > geom.effective_wall_max] = "right"
    else:
        side[coord < geom.effective_wall_min] = "top"
        side[coord > geom.effective_wall_max] = "bottom"
    in_door = np.zeros(len(xy), dtype=bool)
    for center, half_size in zip(geom.door_positions, geom.door_sizes):
        in_door |= (
            (door_coord >= center - half_size - geom.door_margin)
            & (door_coord <= center + half_size + geom.door_margin)
        )
    in_wall_band = (coord >= geom.effective_wall_min) & (coord <= geom.effective_wall_max)
    side[in_wall_band & in_door] = "door"
    return side


def valid_room_indices(xy: np.ndarray, geom: TwoRoomGeometry) -> dict[str, np.ndarray]:
    xy = np.asarray(xy, dtype=np.float32)
    side = vectorized_side(xy, geom)
    in_bounds = (
        (xy[:, 0] >= geom.movement_min)
        & (xy[:, 0] <= geom.movement_max)
        & (xy[:, 1] >= geom.movement_min)
        & (xy[:, 1] <= geom.movement_max)
    )
    if geom.wall_axis == 1:
        rooms = ("left", "right")
    else:
        rooms = ("top", "bottom")
    return {room: np.flatnonzero(in_bounds & (side == room)).astype(np.int64) for room in rooms}
