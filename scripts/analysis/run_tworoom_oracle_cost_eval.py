#!/usr/bin/env python3
"""Run TwoRoom paired eval with latent, oracle-geometry, or hybrid planner costs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from torch import nn
from omegaconf import OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms


REPO_ROOT = Path(__file__).resolve().parents[2]
STABLE_WM = REPO_ROOT / "third_party" / "stable-worldmodel"
LEWM = REPO_ROOT / "third_party" / "le-wm"
if str(STABLE_WM) not in sys.path:
    sys.path.insert(0, str(STABLE_WM))
if str(LEWM) not in sys.path:
    sys.path.insert(0, str(LEWM))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import stable_worldmodel as swm  # noqa: E402
from scripts.analysis.tworoom_topology_labels import default_geometry  # noqa: E402


def img_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def read_manifest(path: Path, limit: int | None) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"manifest {path} has no rows")
    return rows


def resolve_cache_dir(cache_dir: Path | None) -> Path:
    return cache_dir or Path(swm.data.utils.get_cache_dir())


def make_dataset(dataset_name: str, cache_dir: Path | None):
    return swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=["action", "proprio"],
        cache_dir=resolve_cache_dir(cache_dir),
    )


def read_rows(dataset: Any, row_indices: list[int], key: str) -> np.ndarray:
    dataset._open()
    return np.stack([dataset.h5_file[key][idx] for idx in row_indices], axis=0)


def dataset_num_rows(dataset: Any) -> int:
    dataset._open()
    return int(dataset.h5_file["proprio"].shape[0])


def dataset_h5_path(dataset: Any) -> str:
    dataset._open()
    return str(dataset.h5_path)


def validate_dataset_size(dataset: Any, expected_rows: int) -> int:
    actual_rows = dataset_num_rows(dataset)
    if expected_rows > 0 and actual_rows != expected_rows:
        raise ValueError(
            "Unexpected TwoRoom dataset size. "
            f"expected_rows={expected_rows}, actual_rows={actual_rows}, "
            f"h5_path={dataset_h5_path(dataset)}. "
            "This usually means the evaluator is not using the intended dataset cache. "
            "Pass --expected-dataset-rows 0 to disable this optional size check."
        )
    return actual_rows


def validate_manifest_alignment(
    rows: list[dict[str, str]],
    start_proprio: np.ndarray,
    goal_proprio: np.ndarray,
    cache_dir: Path,
    tolerance: float,
) -> None:
    """Fail fast when manifest row ids do not match the opened HDF5 dataset."""
    required = {"start_x", "start_y", "goal_x", "goal_y"}
    if not required.issubset(rows[0]):
        return

    start_xy = np.asarray(
        [[float(r["start_x"]), float(r["start_y"])] for r in rows],
        dtype=np.float32,
    )
    goal_xy = np.asarray(
        [[float(r["goal_x"]), float(r["goal_y"])] for r in rows],
        dtype=np.float32,
    )
    start_err = np.linalg.norm(start_proprio[:, :2] - start_xy, axis=1)
    goal_err = np.linalg.norm(goal_proprio[:, :2] - goal_xy, axis=1)
    worst_start = float(np.max(start_err))
    worst_goal = float(np.max(goal_err))
    if worst_start <= tolerance and worst_goal <= tolerance:
        return

    worst_i = int(np.argmax(np.maximum(start_err, goal_err)))
    raise ValueError(
        "Manifest rows do not match the opened TwoRoom dataset. "
        f"cache_dir={cache_dir}, max_start_xy_error={worst_start:.6g}, "
        f"max_goal_xy_error={worst_goal:.6g}, example_row={worst_i}. "
        "Use the same dataset cache that was used to build the manifest, "
        "or rebuild the manifest from the active dataset cache."
    )


def make_process(dataset: Any) -> dict[str, Any]:
    process: dict[str, Any] = {}
    for col in ["action", "proprio"]:
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]
    return process


def standardize_cost(cost: torch.Tensor) -> torch.Tensor:
    mean = cost.mean(dim=1, keepdim=True)
    std = cost.std(dim=1, keepdim=True).clamp_min(1e-6)
    return (cost - mean) / std


class PairDistanceHead(nn.Module):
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


class TwoRoomGeometryCostModel(torch.nn.Module):
    """CEM cost wrapper for oracle TwoRoom geometry diagnostics.

    The geometry cost is an upper-bound diagnostic: it uses known TwoRoom
    collision/topology and must not be described as a deployable LeWM planner.
    """

    def __init__(
        self,
        action_scaler: Any,
        proprio_scaler: Any,
        geom: Any,
        cost_mode: str,
        latent_model: torch.nn.Module | None = None,
        hybrid_weight: float = 1.0,
        xy_probe: dict[str, np.ndarray] | None = None,
        latent_stats: dict[str, np.ndarray] | None = None,
        pair_head: torch.nn.Module | None = None,
        pair_head_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.latent_model = latent_model
        self.pair_head = pair_head
        self.pair_head_scale = float(pair_head_scale)
        self.cost_mode = cost_mode
        self.hybrid_weight = float(hybrid_weight)
        self.action_dim = int(action_scaler.mean_.shape[0])
        self.register_buffer("action_mean", torch.as_tensor(action_scaler.mean_, dtype=torch.float32))
        self.register_buffer("action_scale", torch.as_tensor(action_scaler.scale_, dtype=torch.float32))
        self.register_buffer("proprio_mean", torch.as_tensor(proprio_scaler.mean_, dtype=torch.float32))
        self.register_buffer("proprio_scale", torch.as_tensor(proprio_scaler.scale_, dtype=torch.float32))

        self.wall_axis = int(geom.wall_axis)
        self.wall_center = float(geom.wall_center)
        self.effective_wall_min = float(geom.effective_wall_min)
        self.effective_wall_max = float(geom.effective_wall_max)
        self.movement_min = float(geom.movement_min)
        self.movement_max = float(geom.movement_max)
        self.speed = float(geom.speed)
        self.door_margin = float(geom.door_margin)
        self.register_buffer("door_positions", torch.as_tensor(geom.door_positions, dtype=torch.float32))
        self.register_buffer("door_sizes", torch.as_tensor(geom.door_sizes, dtype=torch.float32))
        if xy_probe is not None:
            self.register_buffer("xy_coef", torch.as_tensor(xy_probe["coef"], dtype=torch.float32))
            self.register_buffer("xy_intercept", torch.as_tensor(xy_probe["intercept"], dtype=torch.float32))
        else:
            self.xy_coef = None
            self.xy_intercept = None
        if latent_stats is not None:
            self.register_buffer("latent_mean", torch.as_tensor(latent_stats["mean"], dtype=torch.float32))
            self.register_buffer("latent_std", torch.as_tensor(latent_stats["std"], dtype=torch.float32).clamp_min(1e-6))
        else:
            self.latent_mean = None
            self.latent_std = None

    def _inverse_proprio(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.proprio_scale.device)
        return x * self.proprio_scale.view(1, 1, -1) + self.proprio_mean.view(1, 1, -1)

    def _inverse_actions(self, actions: torch.Tensor) -> torch.Tensor:
        b, s, h, flat_dim = actions.shape
        if flat_dim % self.action_dim != 0:
            raise ValueError(f"action candidate dim {flat_dim} is not divisible by action_dim {self.action_dim}")
        block = flat_dim // self.action_dim
        act = actions.reshape(b, s, h, block, self.action_dim)
        act = act * self.action_scale.view(1, 1, 1, 1, -1) + self.action_mean.view(1, 1, 1, 1, -1)
        return torch.clamp(act, -1.0, 1.0)

    def _in_any_door(self, coord: torch.Tensor) -> torch.Tensor:
        in_door = torch.zeros_like(coord, dtype=torch.bool)
        for center, half_size in zip(self.door_positions, self.door_sizes):
            in_door |= (coord >= center - half_size - self.door_margin) & (
                coord <= center + half_size + self.door_margin
            )
        return in_door

    def _apply_collisions(self, pos1: torch.Tensor, pos2: torch.Tensor) -> torch.Tensor:
        pos = pos2.clone()
        pos[..., 0] = pos[..., 0].clamp(self.movement_min, self.movement_max)
        pos[..., 1] = pos[..., 1].clamp(self.movement_min, self.movement_max)

        if self.wall_axis == 1:
            started_left = pos1[..., 0] < self.wall_center
            in_door = self._in_any_door(pos[..., 1])
            hit_from_left = started_left & (pos[..., 0] > self.effective_wall_min) & (~in_door)
            hit_from_right = (~started_left) & (pos[..., 0] < self.effective_wall_max) & (~in_door)
            pos[..., 0] = torch.where(
                hit_from_left,
                torch.full_like(pos[..., 0], self.effective_wall_min - 0.5),
                pos[..., 0],
            )
            pos[..., 0] = torch.where(
                hit_from_right,
                torch.full_like(pos[..., 0], self.effective_wall_max + 0.5),
                pos[..., 0],
            )
        else:
            started_top = pos1[..., 1] < self.wall_center
            in_door = self._in_any_door(pos[..., 0])
            hit_from_top = started_top & (pos[..., 1] > self.effective_wall_min) & (~in_door)
            hit_from_bottom = (~started_top) & (pos[..., 1] < self.effective_wall_max) & (~in_door)
            pos[..., 1] = torch.where(
                hit_from_top,
                torch.full_like(pos[..., 1], self.effective_wall_min - 0.5),
                pos[..., 1],
            )
            pos[..., 1] = torch.where(
                hit_from_bottom,
                torch.full_like(pos[..., 1], self.effective_wall_max + 0.5),
                pos[..., 1],
            )
        return pos

    def _rollout_xy(self, info_dict: dict[str, torch.Tensor], action_candidates: torch.Tensor) -> torch.Tensor:
        proprio_key = "proprio" if "proprio" in info_dict else "state"
        current = self._inverse_proprio(info_dict[proprio_key][:, :, -1, :])
        actions = self._inverse_actions(action_candidates)
        pos = current
        for h in range(actions.shape[2]):
            for j in range(actions.shape[3]):
                pos_next = pos + actions[:, :, h, j, :] * self.speed
                pos = self._apply_collisions(pos, pos_next)
        return pos

    def _euclidean_cost(self, final_xy: torch.Tensor, goal_xy: torch.Tensor) -> torch.Tensor:
        return torch.linalg.norm(final_xy - goal_xy, dim=-1)

    def _geodesic_cost(self, final_xy: torch.Tensor, goal_xy: torch.Tensor) -> torch.Tensor:
        direct = self._euclidean_cost(final_xy, goal_xy)
        if self.wall_axis == 1:
            delta = goal_xy[..., 0] - final_xy[..., 0]
            t = (self.wall_center - final_xy[..., 0]) / delta.clamp(min=1e-6)
            t = torch.where(delta < 0, (self.wall_center - final_xy[..., 0]) / delta.clamp(max=-1e-6), t)
            crossing_coord = final_xy[..., 1] + t * (goal_xy[..., 1] - final_xy[..., 1])
            side_product = (final_xy[..., 0] - self.wall_center) * (goal_xy[..., 0] - self.wall_center)
        else:
            delta = goal_xy[..., 1] - final_xy[..., 1]
            t = (self.wall_center - final_xy[..., 1]) / delta.clamp(min=1e-6)
            t = torch.where(delta < 0, (self.wall_center - final_xy[..., 1]) / delta.clamp(max=-1e-6), t)
            crossing_coord = final_xy[..., 0] + t * (goal_xy[..., 0] - final_xy[..., 0])
            side_product = (final_xy[..., 1] - self.wall_center) * (goal_xy[..., 1] - self.wall_center)

        crosses_between = (t >= 0.0) & (t <= 1.0)
        blocked = (side_product < 0.0) & crosses_between & (~self._in_any_door(crossing_coord))

        via_door = torch.full_like(direct, float("inf"))
        for center in self.door_positions:
            if self.wall_axis == 1:
                door = torch.stack(
                    [
                        torch.full_like(final_xy[..., 0], self.wall_center),
                        torch.full_like(final_xy[..., 1], center),
                    ],
                    dim=-1,
                )
            else:
                door = torch.stack(
                    [
                        torch.full_like(final_xy[..., 0], center),
                        torch.full_like(final_xy[..., 1], self.wall_center),
                    ],
                    dim=-1,
                )
            candidate = torch.linalg.norm(final_xy - door, dim=-1) + torch.linalg.norm(goal_xy - door, dim=-1)
            via_door = torch.minimum(via_door, candidate)
        return torch.where(blocked, via_door, direct)

    def geometry_cost(self, info_dict: dict[str, torch.Tensor], action_candidates: torch.Tensor) -> torch.Tensor:
        goal_key = "goal_proprio" if "goal_proprio" in info_dict else "goal_state"
        goal_xy = self._inverse_proprio(info_dict[goal_key][:, :, -1, :])
        final_xy = self._rollout_xy(info_dict, action_candidates)
        if "geodesic" in self.cost_mode:
            return self._geodesic_cost(final_xy, goal_xy)
        return self._euclidean_cost(final_xy, goal_xy)

    def _decode_xy(self, emb: torch.Tensor) -> torch.Tensor:
        if self.xy_coef is None or self.xy_intercept is None:
            raise ValueError("--xy-probe is required for decoded cost modes")
        return torch.matmul(emb, self.xy_coef.T) + self.xy_intercept

    def decoded_xy_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if self.latent_model is None:
            raise ValueError("--policy is required for decoded cost modes")
        device = next(self.latent_model.parameters()).device
        info = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }
        candidates = action_candidates.to(device)

        goal = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        goal.pop("action", None)
        goal = self.latent_model.encode(goal)
        goal_xy = self._decode_xy(goal["emb"][:, -1]).unsqueeze(1)

        rolled = self.latent_model.rollout(info, candidates)
        final_emb = rolled["predicted_emb"][:, :, -1, :]
        final_xy = self._decode_xy(final_emb)
        goal_xy = goal_xy.expand_as(final_xy)
        if "geodesic" in self.cost_mode:
            return self._geodesic_cost(final_xy, goal_xy)
        return self._euclidean_cost(final_xy, goal_xy)

    def standardized_latent_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if self.latent_model is None:
            raise ValueError("--policy is required for standardized-latent cost mode")
        if self.latent_mean is None or self.latent_std is None:
            raise ValueError("--latent-stats is required for standardized-latent cost mode")
        device = next(self.latent_model.parameters()).device
        info = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }
        candidates = action_candidates.to(device)

        goal = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        goal.pop("action", None)
        goal = self.latent_model.encode(goal)
        goal_emb = goal["emb"][:, -1].unsqueeze(1)

        rolled = self.latent_model.rollout(info, candidates)
        final_emb = rolled["predicted_emb"][:, :, -1, :]
        mean = self.latent_mean.to(final_emb.device).view(1, 1, -1)
        std = self.latent_std.to(final_emb.device).view(1, 1, -1)
        delta = (final_emb - goal_emb.expand_as(final_emb)) / std
        return delta.square().sum(dim=-1)

    def latent_xy_subspace_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if self.latent_model is None:
            raise ValueError("--policy is required for xy latent subspace cost modes")
        if self.xy_coef is None:
            raise ValueError("--xy-probe is required for xy latent subspace cost modes")
        device = next(self.latent_model.parameters()).device
        info = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }
        candidates = action_candidates.to(device)

        goal = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        goal.pop("action", None)
        goal = self.latent_model.encode(goal)
        goal_emb = goal["emb"][:, -1].unsqueeze(1)

        rolled = self.latent_model.rollout(info, candidates)
        final_emb = rolled["predicted_emb"][:, :, -1, :]
        delta = final_emb - goal_emb.expand_as(final_emb)
        basis, _ = torch.linalg.qr(self.xy_coef.to(delta.device).T, mode="reduced")
        rowspace = torch.matmul(delta, basis)
        rowspace_cost = rowspace.square().sum(dim=-1)
        if self.cost_mode == "xy-rowspace-latent":
            return rowspace_cost
        total_cost = delta.square().sum(dim=-1)
        return (total_cost - rowspace_cost).clamp_min(0.0)

    def pair_head_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if self.latent_model is None:
            raise ValueError("--policy is required for pair-head cost mode")
        if self.pair_head is None:
            raise ValueError("--pair-head is required for pair-head cost mode")
        device = next(self.latent_model.parameters()).device
        info = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in info_dict.items()
        }
        candidates = action_candidates.to(device)

        goal = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        goal.pop("action", None)
        goal = self.latent_model.encode(goal)
        goal_emb = goal["emb"][:, -1].unsqueeze(1)

        rolled = self.latent_model.rollout(info, candidates)
        final_emb = rolled["predicted_emb"][:, :, -1, :]
        goal_exp = goal_emb.expand_as(final_emb)
        feats = pair_features(final_emb, goal_exp)
        pred = self.pair_head(feats.reshape(-1, feats.shape[-1])).reshape(final_emb.shape[:2])
        return pred * self.pair_head_scale

    @torch.inference_mode()
    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if self.cost_mode == "latent":
            if self.latent_model is None:
                raise ValueError("--policy is required for cost_mode=latent")
            return self.latent_model.get_cost(dict(info_dict), action_candidates)

        if self.cost_mode.startswith("decoded"):
            return self.decoded_xy_cost(dict(info_dict), action_candidates)

        if self.cost_mode.startswith("latent-plus-decoded"):
            if self.latent_model is None:
                raise ValueError("--policy is required for latent-plus-decoded cost modes")
            latent_cost = self.latent_model.get_cost(dict(info_dict), action_candidates)
            decoded_cost = self.decoded_xy_cost(dict(info_dict), action_candidates)
            return standardize_cost(latent_cost) + self.hybrid_weight * standardize_cost(decoded_cost)

        if self.cost_mode == "standardized-latent":
            return self.standardized_latent_cost(dict(info_dict), action_candidates)

        if self.cost_mode in {"xy-rowspace-latent", "xy-residual-latent"}:
            return self.latent_xy_subspace_cost(dict(info_dict), action_candidates)

        if self.cost_mode == "pair-head":
            return self.pair_head_cost(dict(info_dict), action_candidates)

        if self.cost_mode == "latent-plus-pair-head":
            if self.latent_model is None:
                raise ValueError("--policy is required for latent-plus-pair-head cost mode")
            latent_cost = self.latent_model.get_cost(dict(info_dict), action_candidates)
            pair_cost = self.pair_head_cost(dict(info_dict), action_candidates)
            return standardize_cost(latent_cost) + self.hybrid_weight * standardize_cost(pair_cost)

        geom_cost = self.geometry_cost(info_dict, action_candidates)
        if not self.cost_mode.startswith("latent-plus"):
            return geom_cost

        if self.latent_model is None:
            raise ValueError("--policy is required for latent-plus cost modes")
        latent_cost = self.latent_model.get_cost(dict(info_dict), action_candidates)
        return standardize_cost(latent_cost) + self.hybrid_weight * standardize_cost(geom_cost)


def broadcast_time(value: np.ndarray, shape_prefix: tuple[int, int]) -> np.ndarray:
    return np.broadcast_to(value[:, None, ...], shape_prefix + value.shape[1:])


def update_world_infos(
    world: Any,
    start_pixels: np.ndarray,
    goal_pixels: np.ndarray,
    start_proprio: np.ndarray,
    goal_proprio: np.ndarray,
    start_action: np.ndarray,
) -> None:
    shape_prefix = world.infos["pixels"].shape[:2]
    updates = {
        "pixels": broadcast_time(start_pixels, shape_prefix),
        "goal": broadcast_time(goal_pixels, shape_prefix),
        "proprio": broadcast_time(start_proprio, shape_prefix),
        "state": broadcast_time(start_proprio, shape_prefix),
        "goal_proprio": broadcast_time(goal_proprio, shape_prefix),
        "goal_state": broadcast_time(goal_proprio, shape_prefix),
        "action": broadcast_time(start_action, shape_prefix),
    }
    world.infos.update(updates)


def set_env_states(world: Any, start_proprio: np.ndarray, goal_proprio: np.ndarray) -> None:
    for i, env in enumerate(world.envs.unwrapped.envs):
        env_unwrapped = env.unwrapped
        env_unwrapped._set_state(start_proprio[i])
        env_unwrapped._set_goal_state(goal_proprio[i])


def last_proprio(infos: dict[str, Any]) -> np.ndarray:
    prop = infos.get("proprio")
    if prop is None:
        prop = infos.get("state")
    arr = np.asarray(prop)
    if arr.ndim >= 3:
        return arr[:, -1, :]
    return arr


def room_of(pos: np.ndarray, geom: Any) -> str:
    return geom.side((float(pos[0]), float(pos[1])))


def near_wall(pos: np.ndarray, geom: Any) -> bool:
    x, y = float(pos[0]), float(pos[1])
    coord = x if geom.wall_axis == 1 else y
    door_coord = y if geom.wall_axis == 1 else x
    return (
        geom.effective_wall_min - geom.speed <= coord <= geom.effective_wall_max + geom.speed
        and not geom.in_any_door(door_coord)
    )


def classify_failure(row: dict[str, Any], success: bool, final_room: str, goal_room: str, stuck: bool, ever_goal_room: bool) -> str:
    if success:
        return "success"
    if stuck:
        return "stuck_at_wall"
    if final_room != goal_room:
        return "wrong_room"
    if int(float(row.get("cross_wall", 0))) == 1 and ever_goal_room:
        return "crossed_door_not_precise"
    if int(float(row.get("same_room", 0))) == 1:
        return "same_room_not_precise"
    return "budget_exhausted"


def build_policy(args: argparse.Namespace, dataset: Any, num_envs: int, geom: Any):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    process = make_process(dataset)
    latent_model = None
    uses_latent_rollout = (
        args.cost_mode == "latent"
        or args.cost_mode.startswith("latent-plus")
        or args.cost_mode.startswith("decoded")
        or args.cost_mode == "standardized-latent"
        or args.cost_mode.startswith("xy-")
        or args.cost_mode in {"pair-head", "latent-plus-pair-head"}
    )
    if uses_latent_rollout:
        if not args.policy:
            raise ValueError(f"--policy is required for cost mode {args.cost_mode}")
        latent_model = swm.policy.AutoCostModel(args.policy)
        latent_model = latent_model.to(device)
        latent_model = latent_model.eval()
        latent_model.requires_grad_(False)
        latent_model.interpolate_pos_encoding = True
    xy_probe = None
    if "decoded" in args.cost_mode or args.cost_mode.startswith("xy-"):
        if args.xy_probe is None:
            raise ValueError(f"--xy-probe is required for cost mode {args.cost_mode}")
        with np.load(args.xy_probe) as data:
            xy_probe = {"coef": data["coef"], "intercept": data["intercept"]}
    latent_stats = None
    if args.cost_mode == "standardized-latent":
        if args.latent_stats is None:
            raise ValueError("--latent-stats is required for cost mode standardized-latent")
        with np.load(args.latent_stats) as data:
            latent_stats = {"mean": data["mean"], "std": data["std"]}
    pair_head = None
    pair_head_scale = 1.0
    if args.cost_mode in {"pair-head", "latent-plus-pair-head"}:
        if args.pair_head is None:
            raise ValueError(f"--pair-head is required for cost mode {args.cost_mode}")
        checkpoint = torch.load(args.pair_head, map_location=device, weights_only=False)
        pair_head = PairDistanceHead(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dim=int(checkpoint.get("hidden_dim", 256)),
        ).to(device)
        pair_head.load_state_dict(checkpoint["state_dict"])
        pair_head.eval()
        pair_head.requires_grad_(False)
        pair_head_scale = float(checkpoint.get("target_scale", 1.0))

    model = TwoRoomGeometryCostModel(
        action_scaler=process["action"],
        proprio_scaler=process["proprio"],
        geom=geom,
        cost_mode=args.cost_mode,
        latent_model=latent_model,
        hybrid_weight=args.hybrid_weight,
        xy_probe=xy_probe,
        latent_stats=latent_stats,
        pair_head=pair_head,
        pair_head_scale=pair_head_scale,
    ).to(device)
    model.eval()
    model.requires_grad_(False)

    solver_cfg = OmegaConf.create(
        {
            "_target_": "stable_worldmodel.solver.CEMSolver",
            "batch_size": args.solver_batch_size,
            "num_samples": args.solver_num_samples,
            "var_scale": 1.0,
            "n_steps": args.solver_n_steps,
            "topk": args.solver_topk,
            "device": device,
            "seed": args.solver_seed,
        }
    )
    solver = hydra.utils.instantiate(solver_cfg, model=model)
    plan_config = swm.PlanConfig(
        horizon=args.plan_horizon,
        receding_horizon=args.receding_horizon,
        action_block=args.action_block,
    )
    policy = swm.policy.WorldModelPolicy(
        solver=solver,
        config=plan_config,
        process=process,
        transform=(
            {"pixels": img_transform(args.img_size), "goal": img_transform(args.img_size)}
            if uses_latent_rollout
            else {}
        ),
    )
    return policy, device


def run(args: argparse.Namespace) -> None:
    rows = read_manifest(args.manifest, args.limit)
    dataset_name = rows[0].get("dataset_name") or args.dataset_name
    cache_dir = resolve_cache_dir(args.cache_dir)
    dataset = make_dataset(dataset_name, args.cache_dir)
    actual_dataset_rows = validate_dataset_size(dataset, args.expected_dataset_rows)
    n = len(rows)
    geom = default_geometry()

    start_rows = [int(r["start_row"]) for r in rows]
    goal_rows = [int(r["goal_row"]) for r in rows]
    start_pixels = read_rows(dataset, start_rows, "pixels")
    goal_pixels = read_rows(dataset, goal_rows, "pixels")
    start_proprio = read_rows(dataset, start_rows, "proprio").astype(np.float32)
    goal_proprio = read_rows(dataset, goal_rows, "proprio").astype(np.float32)
    validate_manifest_alignment(
        rows,
        start_proprio,
        goal_proprio,
        cache_dir,
        args.manifest_position_tolerance,
    )
    start_action = read_rows(dataset, start_rows, "action").astype(np.float32)

    cfg_world = {
        "env_name": "swm/TwoRoom-v1",
        "num_envs": n,
        "max_episode_steps": 2 * args.eval_budget,
        "history_size": 1,
        "frame_skip": 1,
    }
    world = swm.World(**cfg_world, image_shape=(args.img_size, args.img_size), verbose=0)
    policy, device = build_policy(args, dataset, n, geom)
    world.set_policy(policy)
    seeds = [args.eval_seed + i for i in range(n)]
    world.reset(seed=seeds, options=[{} for _ in range(n)])
    set_env_states(world, start_proprio, goal_proprio)
    update_world_infos(world, start_pixels, goal_pixels, start_proprio, goal_proprio, start_action)

    successes = np.zeros(n, dtype=bool)
    success_step = np.full(n, -1, dtype=int)
    min_dist = np.linalg.norm(start_proprio - goal_proprio, axis=1).astype(np.float64)
    ever_goal_room = np.zeros(n, dtype=bool)
    goal_rooms = [str(r["goal_room"]) for r in rows]
    start_time = time.time()

    for step in range(args.eval_budget):
        world.infos.update(
            {
                "goal": broadcast_time(goal_pixels, world.infos["pixels"].shape[:2]),
                "goal_proprio": broadcast_time(goal_proprio, world.infos["pixels"].shape[:2]),
                "goal_state": broadcast_time(goal_proprio, world.infos["pixels"].shape[:2]),
            }
        )
        world.step()
        current = last_proprio(world.infos)
        dists = np.linalg.norm(current - goal_proprio, axis=1)
        min_dist = np.minimum(min_dist, dists)
        newly_success = np.logical_and(~successes, world.terminateds)
        success_step[newly_success] = step + 1
        successes = np.logical_or(successes, world.terminateds)
        for i in range(n):
            if room_of(current[i], geom) == goal_rooms[i]:
                ever_goal_room[i] = True
        world.envs.unwrapped._autoreset_envs = np.zeros((n,))

    elapsed = time.time() - start_time
    final = last_proprio(world.infos)
    final_dist = np.linalg.norm(final - goal_proprio, axis=1)
    per_episode: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        final_room = room_of(final[i], geom)
        stuck = near_wall(final[i], geom) and not successes[i]
        out = dict(row)
        out.update(
            {
                "success": int(successes[i]),
                "success_step": int(success_step[i]),
                "final_distance_to_target": float(final_dist[i]),
                "min_distance_to_target": float(min_dist[i]),
                "final_room": final_room,
                "eval_goal_room": goal_rooms[i],
                "ever_crossed_door": int(ever_goal_room[i]) if int(float(row.get("cross_wall", 0))) == 1 else 0,
                "stuck_near_wall": int(stuck),
                "timeout": int(not successes[i]),
                "failure_type": classify_failure(row, bool(successes[i]), final_room, goal_rooms[i], stuck, bool(ever_goal_room[i])),
                "eval_budget": args.eval_budget,
                "eval_seed": args.eval_seed,
                "solver_seed": args.solver_seed,
                "solver_n_steps": args.solver_n_steps,
                "solver_num_samples": args.solver_num_samples,
                "solver_topk": args.solver_topk,
                "device": device,
                "policy": args.policy,
                "xy_probe": str(args.xy_probe) if args.xy_probe else "",
                "latent_stats": str(args.latent_stats) if args.latent_stats else "",
                "pair_head": str(args.pair_head) if args.pair_head else "",
                "cost_mode": args.cost_mode,
                "hybrid_weight": args.hybrid_weight,
            }
        )
        per_episode.append(out)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_path = args.output_dir / "per_episode.csv"
    with per_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_episode[0].keys()))
        writer.writeheader()
        writer.writerows(per_episode)

    success_rate = float(np.mean(successes) * 100.0)
    summary = {
        "success_rate": success_rate,
        "num_eval": n,
        "evaluation_time_total_sec": elapsed,
        "manifest": str(args.manifest),
        "dataset_cache_dir": str(cache_dir),
        "dataset_h5_path": dataset_h5_path(dataset),
        "dataset_num_rows": actual_dataset_rows,
        "policy": args.policy,
        "xy_probe": str(args.xy_probe) if args.xy_probe else "",
        "latent_stats": str(args.latent_stats) if args.latent_stats else "",
        "pair_head": str(args.pair_head) if args.pair_head else "",
        "cost_mode": args.cost_mode,
        "hybrid_weight": args.hybrid_weight,
        "eval_budget": args.eval_budget,
        "solver": {
            "n_steps": args.solver_n_steps,
            "num_samples": args.solver_num_samples,
            "topk": args.solver_topk,
            "seed": args.solver_seed,
        },
        "world": cfg_world,
        "per_episode_csv": str(per_path),
    }
    with (args.output_dir / "summary_metrics.json").open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    with (args.output_dir / "official_eval.txt").open("w") as f:
        f.write("==== CONFIG ====\n")
        f.write(json.dumps(summary, indent=2, sort_keys=True))
        f.write("\n\n==== RESULTS ====\n")
        f.write(f"metrics: {{'success_rate': {success_rate}, 'num_eval': {n}}}\n")
        f.write(f"evaluation_time: {elapsed} seconds\n")

    print("wrote", per_path)
    print(
        "success_rate",
        success_rate,
        "num_eval",
        n,
        "cost_mode",
        args.cost_mode,
        "elapsed",
        round(elapsed, 3),
    )
    world.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--policy", default="")
    parser.add_argument(
        "--cost-mode",
        default="geometry-geodesic",
        choices=[
            "latent",
            "standardized-latent",
            "geometry-euclidean",
            "geometry-geodesic",
            "decoded-euclidean",
            "decoded-geodesic",
            "latent-plus-euclidean",
            "latent-plus-geodesic",
            "latent-plus-decoded-euclidean",
            "latent-plus-decoded-geodesic",
            "xy-rowspace-latent",
            "xy-residual-latent",
            "pair-head",
            "latent-plus-pair-head",
        ],
    )
    parser.add_argument("--hybrid-weight", type=float, default=1.0)
    parser.add_argument("--xy-probe", type=Path)
    parser.add_argument("--latent-stats", type=Path)
    parser.add_argument("--pair-head", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="tworoom")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--expected-dataset-rows", type=int, default=0)
    parser.add_argument("--manifest-position-tolerance", type=float, default=1e-3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--solver-seed", type=int, default=42)
    parser.add_argument("--solver-n-steps", type=int, default=10)
    parser.add_argument("--solver-num-samples", type=int, default=300)
    parser.add_argument("--solver-topk", type=int, default=30)
    parser.add_argument("--solver-batch-size", type=int, default=1)
    parser.add_argument("--plan-horizon", type=int, default=5)
    parser.add_argument("--receding-horizon", type=int, default=5)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
