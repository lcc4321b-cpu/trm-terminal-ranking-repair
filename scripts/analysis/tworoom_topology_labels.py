#!/usr/bin/env python3
"""Topology labels for Stable-WorldModel TwoRoom start/goal pairs.

This script intentionally derives default geometry from TwoRoomEnv and uses the
environment collision method in self-tests. It is an analysis helper only; it
does not modify training or evaluation behavior.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
STABLE_WM = REPO_ROOT / "third_party" / "stable-worldmodel"
if str(STABLE_WM) not in sys.path:
    sys.path.insert(0, str(STABLE_WM))

from stable_worldmodel.envs.two_room.env import TwoRoomEnv  # noqa: E402


@dataclass(frozen=True)
class TwoRoomGeometry:
    img_size: float
    border_size: float
    wall_center: float
    wall_axis: int
    wall_thickness: float
    agent_radius: float
    speed: float
    door_positions: tuple[float, ...]
    door_sizes: tuple[float, ...]
    door_margin: float = 1.75

    @classmethod
    def from_env(cls, env: TwoRoomEnv) -> "TwoRoomGeometry":
        env._cache_params()
        agent_radius = float(env.variation_space["agent"]["radius"].value.item())
        speed = float(env.variation_space["agent"]["speed"].value.item())
        door_positions = tuple(float(x) for x in env.door_positions[: env.num_doors])
        door_sizes = tuple(float(x) for x in env.door_sizes[: env.num_doors])
        return cls(
            img_size=float(env.IMG_SIZE),
            border_size=float(env.BORDER_SIZE),
            wall_center=float(env.WALL_CENTER),
            wall_axis=int(env.wall_axis),
            wall_thickness=float(env.wall_thickness),
            agent_radius=agent_radius,
            speed=speed,
            door_positions=door_positions,
            door_sizes=door_sizes,
        )

    @property
    def wall_half(self) -> float:
        return math.floor(self.wall_thickness / 2.0)

    @property
    def effective_wall_min(self) -> float:
        return self.wall_center - self.wall_half - self.agent_radius

    @property
    def effective_wall_max(self) -> float:
        return self.wall_center + self.wall_half + self.agent_radius

    @property
    def movement_min(self) -> float:
        return self.border_size + self.agent_radius

    @property
    def movement_max(self) -> float:
        return self.img_size - self.border_size - self.agent_radius

    def side(self, xy: Iterable[float]) -> str:
        x, y = _xy(xy)
        coord = x if self.wall_axis == 1 else y
        if coord < self.effective_wall_min:
            return "left" if self.wall_axis == 1 else "top"
        if coord > self.effective_wall_max:
            return "right" if self.wall_axis == 1 else "bottom"
        door_coord = y if self.wall_axis == 1 else x
        if self.in_any_door(door_coord):
            return "door"
        return "wall"

    def in_any_door(self, coord_1d: float, margin: float | None = None) -> bool:
        margin = self.door_margin if margin is None else float(margin)
        for center, half_size in zip(self.door_positions, self.door_sizes):
            if center - half_size - margin <= coord_1d <= center + half_size + margin:
                return True
        return False

    def door_points(self) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for center in self.door_positions:
            if self.wall_axis == 1:
                points.append((self.wall_center, center))
            else:
                points.append((center, self.wall_center))
        return points

    def valid_point(self, xy: Iterable[float]) -> bool:
        x, y = _xy(xy)
        if x < self.movement_min or x > self.movement_max:
            return False
        if y < self.movement_min or y > self.movement_max:
            return False
        return self.side((x, y)) != "wall"


def _xy(xy: Iterable[float]) -> tuple[float, float]:
    vals = list(xy)
    if len(vals) != 2:
        raise ValueError(f"expected 2D xy coordinate, got {xy!r}")
    return float(vals[0]), float(vals[1])


def euclidean(a: Iterable[float], b: Iterable[float]) -> float:
    ax, ay = _xy(a)
    bx, by = _xy(b)
    return math.hypot(ax - bx, ay - by)


def wall_blocked(start: Iterable[float], goal: Iterable[float], geom: TwoRoomGeometry) -> bool:
    """Return whether straight-line motion crosses the effective wall outside a door."""
    sx, sy = _xy(start)
    gx, gy = _xy(goal)
    start_side = geom.side((sx, sy))
    goal_side = geom.side((gx, gy))
    if start_side in {"wall"} or goal_side in {"wall"}:
        return True
    if start_side == goal_side or "door" in {start_side, goal_side}:
        return False

    if geom.wall_axis == 1:
        dx = gx - sx
        if abs(dx) < 1e-9:
            return False
        t = (geom.wall_center - sx) / dx
        if t < 0.0 or t > 1.0:
            return False
        crossing_coord = sy + t * (gy - sy)
    else:
        dy = gy - sy
        if abs(dy) < 1e-9:
            return False
        t = (geom.wall_center - sy) / dy
        if t < 0.0 or t > 1.0:
            return False
        crossing_coord = sx + t * (gx - sx)

    return not geom.in_any_door(crossing_coord)


def approx_geodesic(start: Iterable[float], goal: Iterable[float], geom: TwoRoomGeometry) -> float:
    if not wall_blocked(start, goal, geom):
        return euclidean(start, goal)

    door_lengths = []
    for door in geom.door_points():
        door_lengths.append(euclidean(start, door) + euclidean(door, goal))
    return min(door_lengths) if door_lengths else float("inf")


def nearest_door_distance(point: Iterable[float], geom: TwoRoomGeometry) -> float:
    doors = geom.door_points()
    if not doors:
        return float("inf")
    return min(euclidean(point, door) for door in doors)


def label_pair(
    start: Iterable[float],
    goal: Iterable[float],
    geom: TwoRoomGeometry,
    eval_budget: float | None = None,
) -> dict[str, float | int | str]:
    start_xy = _xy(start)
    goal_xy = _xy(goal)
    start_side = geom.side(start_xy)
    goal_side = geom.side(goal_xy)
    same_room = int(start_side == goal_side and start_side not in {"door", "wall"})
    cross_wall = int(
        start_side not in {"door", "wall"}
        and goal_side not in {"door", "wall"}
        and start_side != goal_side
    )
    blocked = int(wall_blocked(start_xy, goal_xy, geom))
    geo = approx_geodesic(start_xy, goal_xy, geom)
    approx_min_steps = geo / geom.speed if math.isfinite(geo) and geom.speed > 0 else float("inf")
    budget_margin = (
        float(eval_budget) - approx_min_steps if eval_budget is not None else float("nan")
    )
    return {
        "start_room": start_side,
        "goal_room": goal_side,
        "same_room": same_room,
        "cross_wall": cross_wall,
        "wall_blocked": blocked,
        "door_required": int(cross_wall and blocked),
        "euclidean_distance": euclidean(start_xy, goal_xy),
        "approx_geodesic_distance": geo,
        "approx_min_steps": approx_min_steps,
        "start_to_door_distance": nearest_door_distance(start_xy, geom),
        "goal_to_door_distance": nearest_door_distance(goal_xy, geom),
        "budget_margin": budget_margin,
        "start_valid": int(geom.valid_point(start_xy)),
        "goal_valid": int(geom.valid_point(goal_xy)),
    }


def default_geometry() -> TwoRoomGeometry:
    env = TwoRoomEnv()
    env.reset(seed=0)
    return TwoRoomGeometry.from_env(env)


def label_csv(input_csv: Path, output_csv: Path, geom: TwoRoomGeometry, eval_budget: float | None) -> None:
    with input_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if reader.fieldnames is None:
            raise ValueError(f"{input_csv} has no header")
        fieldnames = list(reader.fieldnames)

    label_names: list[str] = []
    labeled_rows: list[dict[str, str]] = []
    for row in rows:
        start = (float(row["start_x"]), float(row["start_y"]))
        goal = (float(row["goal_x"]), float(row["goal_y"]))
        labels = label_pair(start, goal, geom, eval_budget=eval_budget)
        if not label_names:
            label_names = list(labels.keys())
        out = dict(row)
        for key, value in labels.items():
            out[key] = str(value)
        labeled_rows.append(out)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + [k for k in label_names if k not in fieldnames])
        writer.writeheader()
        writer.writerows(labeled_rows)


def _assert(name: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(name)


def self_test() -> None:
    env = TwoRoomEnv()
    env.reset(seed=0)
    geom = TwoRoomGeometry.from_env(env)

    same = label_pair((45, 60), (80, 140), geom, eval_budget=50)
    cross = label_pair((60, 112), (164, 112), geom, eval_budget=50)
    through_door = label_pair((60, 49), (164, 49), geom, eval_budget=50)
    wall_edge = label_pair((geom.effective_wall_min - 1, 20), (geom.effective_wall_max + 1, 20), geom, eval_budget=50)

    _assert("same_room example", same["same_room"] == 1 and same["cross_wall"] == 0)
    _assert("cross_wall example", cross["cross_wall"] == 1 and cross["door_required"] == 1)
    _assert("door line example", through_door["cross_wall"] == 1 and through_door["wall_blocked"] == 0)
    _assert("wall edge example", wall_edge["wall_blocked"] == 1)
    _assert("geodesic >= euclidean", cross["approx_geodesic_distance"] >= cross["euclidean_distance"])

    rng = np.random.default_rng(0)
    valid = 0
    checked = 0
    for _ in range(128):
        start = rng.uniform(geom.movement_min, geom.movement_max, size=2)
        goal = rng.uniform(geom.movement_min, geom.movement_max, size=2)
        if not geom.valid_point(start) or not geom.valid_point(goal):
            continue
        labels = label_pair(start, goal, geom)
        # Collision consistency smoke: if a full step toward the goal is not wall-blocked,
        # env collision should move in the requested direction rather than clamp at wall.
        direction = goal - start
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            continue
        action = direction / norm
        env.agent_position = env.agent_position.new_tensor(start)
        new_pos = env._apply_collisions(env.agent_position, env.agent_position + env.agent_position.new_tensor(action) * geom.speed)
        moved = np.linalg.norm(new_pos.detach().cpu().numpy() - start)
        if labels["wall_blocked"] == 0:
            _assert("unblocked one-step movement", moved > 0.1)
        valid += 1
        checked += 1

    _assert("random valid point coverage", valid >= 20)
    print(
        "self-test passed: "
        f"wall_axis={geom.wall_axis}, wall_center={geom.wall_center}, "
        f"wall_thickness={geom.wall_thickness}, doors={geom.door_points()}, "
        f"checked={checked}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--eval-budget", type=float, default=None)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    geom = default_geometry()
    if args.self_test:
        self_test()
    if args.input_csv or args.output_csv:
        if not args.input_csv or not args.output_csv:
            raise SystemExit("--input-csv and --output-csv must be provided together")
        label_csv(args.input_csv, args.output_csv, geom, args.eval_budget)


if __name__ == "__main__":
    main()
