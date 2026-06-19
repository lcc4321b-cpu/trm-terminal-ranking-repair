#!/usr/bin/env python3
"""Build TwoRoom start-goal manifests for held-out wall/door layouts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (
    REPO_ROOT / "third_party" / "stable-worldmodel",
    REPO_ROOT / "third_party" / "le-wm",
    REPO_ROOT,
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.analysis.train_tworoom_pair_distance_head import (  # noqa: E402
    dataset_array,
    make_dataset,
    resolve_cache_dir,
)
from scripts.analysis.tworoom_layout_variants import (  # noqa: E402
    available_variants,
    valid_room_indices,
    variant_geometry,
    variant_init,
)
from scripts.analysis.tworoom_topology_labels import label_pair  # noqa: E402


def bin_label(value: float, width: float = 40.0) -> str:
    if not math.isfinite(value):
        return "nan"
    lo = int(math.floor(value / width) * width)
    hi = int(lo + width)
    return f"[{lo},{hi})"


def accept_pair(rec: dict[str, Any], args: argparse.Namespace, want_cross: bool) -> bool:
    if int(rec["start_valid"]) != 1 or int(rec["goal_valid"]) != 1:
        return False
    if rec["start_room"] in {"door", "wall"} or rec["goal_room"] in {"door", "wall"}:
        return False
    if want_cross and int(rec["cross_wall"]) != 1:
        return False
    if (not want_cross) and int(rec["same_room"]) != 1:
        return False
    geo = float(rec["approx_geodesic_distance"])
    if geo < args.min_geodesic or geo > args.max_geodesic:
        return False
    margin = float(rec["budget_margin"])
    if margin < args.min_budget_margin or margin > args.max_budget_margin:
        return False
    return True


def sample_pairs(
    xy: np.ndarray,
    rooms: dict[str, np.ndarray],
    args: argparse.Namespace,
    layout_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    geom = variant_geometry(layout_name)
    rng = np.random.default_rng(args.seed)
    room_names = list(rooms)
    if len(room_names) != 2 or any(len(rooms[r]) < 2 for r in room_names):
        raise RuntimeError(f"layout={layout_name} does not have two usable room pools: { {k: len(v) for k, v in rooms.items()} }")

    target_cross = int(round(args.num_pairs * args.cross_fraction))
    targets = [(True, target_cross), (False, args.num_pairs - target_cross)]
    rows: list[dict[str, Any]] = []
    used: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(args.num_pairs * 5000, 50000)

    for want_cross, count in targets:
        made = 0
        while made < count and attempts < max_attempts:
            attempts += 1
            if want_cross:
                if rng.random() < 0.5:
                    start_room, goal_room = room_names[0], room_names[1]
                else:
                    start_room, goal_room = room_names[1], room_names[0]
            else:
                start_room = goal_room = str(rng.choice(room_names))
            a = int(rng.choice(rooms[start_room]))
            b = int(rng.choice(rooms[goal_room]))
            if a == b or (a, b) in used:
                continue
            rec = label_pair(xy[a], xy[b], geom, eval_budget=args.eval_budget)
            if not accept_pair(rec, args, want_cross):
                continue
            used.add((a, b))
            out = {
                "dataset_name": args.dataset_name,
                "layout_variant": layout_name,
                "same_variation": 0,
                "start_row": a,
                "goal_row": b,
                "start_x": float(xy[a, 0]),
                "start_y": float(xy[a, 1]),
                "goal_x": float(xy[b, 0]),
                "goal_y": float(xy[b, 1]),
            }
            out.update(rec)
            out.update(
                {
                    "euclidean_bin": bin_label(float(rec["euclidean_distance"])),
                    "geodesic_bin": bin_label(float(rec["approx_geodesic_distance"])),
                    "start_door_bin": bin_label(float(rec["start_to_door_distance"])),
                    "goal_door_bin": bin_label(float(rec["goal_to_door_distance"])),
                    "budget_margin_bin": bin_label(float(rec["budget_margin"]), width=10.0),
                }
            )
            rows.append(out)
            made += 1
        if made < count:
            raise RuntimeError(
                f"layout={layout_name} only sampled {made}/{count} for "
                f"{'cross' if want_cross else 'same'} after {attempts} attempts"
            )

    rng.shuffle(rows)
    diagnostics = {
        "layout_variant": layout_name,
        "variant_init": variant_init(layout_name),
        "num_pairs": len(rows),
        "attempts": attempts,
        "room_pool_sizes": {k: int(len(v)) for k, v in rooms.items()},
        "cross_wall": int(sum(int(r["cross_wall"]) for r in rows)),
        "same_room": int(sum(int(r["same_room"]) for r in rows)),
        "door_required": int(sum(int(r["door_required"]) for r in rows)),
        "mean_geodesic": float(np.mean([float(r["approx_geodesic_distance"]) for r in rows])),
        "mean_budget_margin": float(np.mean([float(r["budget_margin"]) for r in rows])),
    }
    return rows, diagnostics


def write_manifest(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    dataset = make_dataset(args.dataset_name, args.cache_dir, "proprio", ["proprio"])
    xy = dataset_array(dataset, "proprio").astype(np.float32)
    if args.max_rows > 0:
        xy = xy[: args.max_rows]
    all_diag = []
    for layout_name in args.variants:
        geom = variant_geometry(layout_name)
        rooms = valid_room_indices(xy[:, :2], geom)
        rows, diag = sample_pairs(xy[:, :2], rooms, args, layout_name)
        out_path = args.output_dir / f"{layout_name}_n{len(rows)}_seed{args.seed}.csv"
        write_manifest(rows, out_path)
        diag["manifest"] = str(out_path)
        all_diag.append(diag)
        print(json.dumps(diag, indent=2, sort_keys=True))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "layout_manifest_diagnostics.json").open("w") as f:
        json.dump(
            {
                "dataset_name": args.dataset_name,
                "cache_dir": str(resolve_cache_dir(args.cache_dir)),
                "variants": all_diag,
                "config": vars(args),
            },
            f,
            indent=2,
            sort_keys=True,
            default=str,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="tworoom")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--variants", nargs="+", default=["vertical_door88", "vertical_door150", "horizontal_door88"])
    parser.add_argument("--num-pairs", type=int, default=100)
    parser.add_argument("--cross-fraction", type=float, default=0.5)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--min-geodesic", type=float, default=120.0)
    parser.add_argument("--max-geodesic", type=float, default=205.0)
    parser.add_argument("--min-budget-margin", type=float, default=5.0)
    parser.add_argument("--max-budget-margin", type=float, default=30.0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=607)
    parser.add_argument("--list-variants", action="store_true")
    args = parser.parse_args()
    if args.list_variants:
        print("\n".join(available_variants()))
        raise SystemExit(0)
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
