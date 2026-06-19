#!/usr/bin/env python3
"""Evaluate TRM costs on true TwoRoom wall/door layout variants."""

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

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (
    REPO_ROOT / "third_party" / "stable-worldmodel",
    REPO_ROOT / "third_party" / "le-wm",
    REPO_ROOT,
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import stable_worldmodel as swm  # noqa: E402
from scripts.analysis.run_tworoom_extra_metric_eval import (  # noqa: E402
    best_index,
    build_policy,
    clone_info,
    expand_for_candidates,
    rank_percentile,
    spearman,
    transform_pixels,
    transform_vector,
)
from scripts.analysis.run_tworoom_oracle_cost_eval import (  # noqa: E402
    broadcast_time,
    classify_failure,
    dataset_h5_path,
    img_transform,
    last_proprio,
    make_dataset,
    near_wall,
    read_manifest,
    read_rows,
    resolve_cache_dir,
    room_of,
    set_env_states,
    update_world_infos,
    validate_dataset_size,
    validate_manifest_alignment,
)
from scripts.analysis.tworoom_layout_variants import (  # noqa: E402
    render_variant_pixels,
    variant_geometry,
    variant_init,
)
from scripts.analysis.tworoom_topology_labels import label_pair  # noqa: E402


def relabel_rows(
    rows: list[dict[str, str]],
    geom: Any,
    start_proprio: np.ndarray,
    goal_proprio: np.ndarray,
    eval_budget: int,
    layout_variant: str,
) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    for row, start, goal in zip(rows, start_proprio, goal_proprio, strict=True):
        labels = label_pair(start[:2], goal[:2], geom, eval_budget=eval_budget)
        out = dict(row)
        out["layout_variant"] = layout_variant
        for key, value in labels.items():
            out[key] = value
        out_rows.append(out)
    return out_rows


def load_layout_context(args: argparse.Namespace):
    rows = read_manifest(args.manifest, args.limit)
    dataset_name = rows[0].get("dataset_name") or args.dataset_name
    cache_dir = resolve_cache_dir(args.cache_dir)
    dataset = make_dataset(dataset_name, args.cache_dir)
    actual_dataset_rows = validate_dataset_size(dataset, args.expected_dataset_rows)
    layout_init = variant_init(args.layout_variant)
    geom = variant_geometry(args.layout_variant)
    start_rows = [int(r["start_row"]) for r in rows]
    goal_rows = [int(r["goal_row"]) for r in rows]
    start_proprio = read_rows(dataset, start_rows, "proprio").astype(np.float32)
    goal_proprio = read_rows(dataset, goal_rows, "proprio").astype(np.float32)
    start_action = read_rows(dataset, start_rows, "action").astype(np.float32)
    validate_manifest_alignment(rows, start_proprio, goal_proprio, cache_dir, args.manifest_position_tolerance)
    rows = relabel_rows(rows, geom, start_proprio, goal_proprio, args.eval_budget, args.layout_variant)
    valid = np.asarray([int(r["start_valid"]) == 1 and int(r["goal_valid"]) == 1 for r in rows], dtype=bool)
    if args.require_valid and not bool(valid.all()):
        bad = int((~valid).sum())
        raise ValueError(f"{bad} manifest rows are invalid under layout_variant={args.layout_variant}")
    start_pixels = render_variant_pixels(
        start_proprio[:, :2],
        layout_init,
        img_size=args.img_size,
        target_xy=goal_proprio[:, :2],
    )
    goal_pixels = render_variant_pixels(
        goal_proprio[:, :2],
        layout_init,
        img_size=args.img_size,
        target_xy=goal_proprio[:, :2],
    )
    return (
        rows,
        dataset,
        actual_dataset_rows,
        geom,
        layout_init,
        start_pixels,
        goal_pixels,
        start_proprio,
        goal_proprio,
        start_action,
        cache_dir,
    )


def run_closed_loop(args: argparse.Namespace) -> None:
    (
        rows,
        dataset,
        actual_dataset_rows,
        geom,
        layout_init,
        start_pixels,
        goal_pixels,
        start_proprio,
        goal_proprio,
        start_action,
        cache_dir,
    ) = load_layout_context(args)
    n = len(rows)
    cfg_world = {
        "env_name": "swm/TwoRoom-v1",
        "num_envs": n,
        "max_episode_steps": 2 * args.eval_budget,
        "history_size": 1,
        "frame_skip": 1,
        "init_value": layout_init,
    }
    world = swm.World(**cfg_world, image_shape=(args.img_size, args.img_size), verbose=0)
    policy, _, _, device = build_policy(args, dataset, geom)
    world.set_policy(policy)
    reset_options = [{"variation_values": layout_init} for _ in range(n)]
    world.reset(seed=[args.eval_seed + i for i in range(n)], options=reset_options)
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
                "metric_checkpoint": str(args.metric_checkpoint) if args.metric_checkpoint else "",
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
    summary = {
        "layout_variant": args.layout_variant,
        "variant_init": layout_init,
        "success_rate": float(np.mean(successes) * 100.0),
        "mean_final_distance_to_target": float(np.mean(final_dist)),
        "median_final_distance_to_target": float(np.median(final_dist)),
        "num_eval": n,
        "evaluation_time_total_sec": elapsed,
        "manifest": str(args.manifest),
        "dataset_cache_dir": str(cache_dir),
        "dataset_h5_path": dataset_h5_path(dataset),
        "dataset_num_rows": actual_dataset_rows,
        "policy": args.policy,
        "metric_checkpoint": str(args.metric_checkpoint) if args.metric_checkpoint else "",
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
    print(json.dumps(summary, indent=2, sort_keys=True))
    world.close()


def run_ranking(args: argparse.Namespace) -> None:
    (
        rows,
        dataset,
        actual_dataset_rows,
        geom,
        layout_init,
        start_pixels,
        goal_pixels,
        start_proprio,
        goal_proprio,
        start_action,
        cache_dir,
    ) = load_layout_context(args)
    _, model, process, device = build_policy(args, dataset, geom)
    transform = img_transform(args.img_size)
    generator = torch.Generator(device=device).manual_seed(args.candidate_seed)
    action_dim = int(process["action"].mean_.shape[0]) * args.action_block
    records: list[dict[str, Any]] = []
    start_time = time.time()
    for i, row in enumerate(rows):
        base_info = {
            "pixels": transform_pixels(start_pixels[i : i + 1], transform, device),
            "goal": transform_pixels(goal_pixels[i : i + 1], transform, device),
            "proprio": transform_vector(start_proprio[i : i + 1], process["proprio"], device),
            "state": transform_vector(start_proprio[i : i + 1], process["proprio"], device),
            "goal_proprio": transform_vector(goal_proprio[i : i + 1], process["proprio"], device),
            "goal_state": transform_vector(goal_proprio[i : i + 1], process["proprio"], device),
            "action": transform_vector(start_action[i : i + 1], process["action"], device),
        }
        info = expand_for_candidates(base_info, args.num_candidates)
        candidates = torch.randn(
            1,
            args.num_candidates,
            args.plan_horizon,
            action_dim,
            generator=generator,
            device=device,
        )
        candidates[:, 0] = 0.0
        with torch.inference_mode():
            selector = model.get_cost(clone_info(info), candidates).detach().cpu().numpy()[0]
            latent = model.latent_model.get_cost(clone_info(info), candidates).detach().cpu().numpy()[0]
            model.cost_mode = "geometry-geodesic"
            oracle_geodesic = model.geometry_cost(clone_info(info), candidates).detach().cpu().numpy()[0]
            model.cost_mode = "geometry-euclidean"
            oracle_euclidean = model.geometry_cost(clone_info(info), candidates).detach().cpu().numpy()[0]
            model.cost_mode = args.cost_mode
        sel_best = best_index(selector)
        oracle_geo_best = best_index(oracle_geodesic)
        oracle_euc_best = best_index(oracle_euclidean)
        rec = dict(row)
        rec.update(
            {
                "episode_index": i,
                "layout_variant": args.layout_variant,
                "cost_mode": args.cost_mode,
                "num_candidates": args.num_candidates,
                "selector_vs_oracle_geodesic_spearman": spearman(selector, oracle_geodesic),
                "selector_vs_oracle_euclidean_spearman": spearman(selector, oracle_euclidean),
                "latent_vs_oracle_geodesic_spearman": spearman(latent, oracle_geodesic),
                "selected_oracle_geodesic": float(oracle_geodesic[sel_best]),
                "selected_oracle_euclidean": float(oracle_euclidean[sel_best]),
                "oracle_best_geodesic": float(oracle_geodesic[oracle_geo_best]),
                "oracle_best_euclidean": float(oracle_euclidean[oracle_euc_best]),
                "oracle_geodesic_best_rank_pct": rank_percentile(selector, oracle_geo_best),
                "oracle_euclidean_best_rank_pct": rank_percentile(selector, oracle_euc_best),
                "selector_best_index": int(sel_best),
                "oracle_geodesic_best_index": int(oracle_geo_best),
            }
        )
        records.append(rec)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / "candidate_ranking_rows.csv"
    with rows_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    df = pd.DataFrame(records)
    metric_cols = [
        "selector_vs_oracle_geodesic_spearman",
        "selector_vs_oracle_euclidean_spearman",
        "latent_vs_oracle_geodesic_spearman",
        "selected_oracle_geodesic",
        "selected_oracle_euclidean",
        "oracle_best_geodesic",
        "oracle_best_euclidean",
        "oracle_geodesic_best_rank_pct",
        "oracle_euclidean_best_rank_pct",
    ]
    summary = df[metric_cols].mean().to_frame("mean").T
    summary.insert(0, "layout_variant", args.layout_variant)
    summary.insert(1, "cost_mode", args.cost_mode)
    summary.insert(2, "num_eval", len(df))
    summary.to_csv(args.output_dir / "candidate_ranking_summary.csv", index=False)
    df.groupby("cross_wall")[metric_cols].mean().to_csv(args.output_dir / "candidate_ranking_by_cross_wall.csv")
    meta = {
        "mode": "rank",
        "layout_variant": args.layout_variant,
        "variant_init": layout_init,
        "manifest": str(args.manifest),
        "policy": args.policy,
        "metric_checkpoint": str(args.metric_checkpoint) if args.metric_checkpoint else "",
        "cost_mode": args.cost_mode,
        "hybrid_weight": args.hybrid_weight,
        "dataset_cache_dir": str(cache_dir),
        "dataset_num_rows": actual_dataset_rows,
        "num_eval": len(rows),
        "num_candidates": args.num_candidates,
        "candidate_seed": args.candidate_seed,
        "elapsed_sec": time.time() - start_time,
        "rows_csv": str(rows_path),
    }
    with (args.output_dir / "candidate_ranking_meta.json").open("w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    print(summary.round(3).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["eval", "rank"], required=True)
    parser.add_argument("--layout-variant", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument(
        "--cost-mode",
        required=True,
        choices=[
            "latent",
            "standardized-latent",
            "linear-metric",
            "mahalanobis-metric",
            "ranking-head",
            "extra-pair-head",
            "latent-plus-linear-metric",
            "latent-plus-mahalanobis-metric",
            "latent-plus-ranking-head",
            "latent-plus-extra-pair-head",
        ],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="tworoom")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--expected-dataset-rows", type=int, default=0)
    parser.add_argument("--manifest-position-tolerance", type=float, default=1e-3)
    parser.add_argument("--require-valid", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--metric-checkpoint", type=Path)
    parser.add_argument("--latent-stats", type=Path)
    parser.add_argument("--pair-head", type=Path)
    parser.add_argument("--hybrid-weight", type=float, default=1.0)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=44)
    parser.add_argument("--solver-seed", type=int, default=44)
    parser.add_argument("--solver-n-steps", type=int, default=10)
    parser.add_argument("--solver-num-samples", type=int, default=300)
    parser.add_argument("--solver-topk", type=int, default=30)
    parser.add_argument("--solver-batch-size", type=int, default=1)
    parser.add_argument("--num-candidates", type=int, default=300)
    parser.add_argument("--candidate-seed", type=int, default=123)
    parser.add_argument("--plan-horizon", type=int, default=5)
    parser.add_argument("--receding-horizon", type=int, default=5)
    parser.add_argument("--action-block", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    if args.cost_mode == "standardized-latent" and args.latent_stats is None:
        raise ValueError("--latent-stats is required for standardized-latent")
    if args.cost_mode not in {"latent", "standardized-latent"} and args.metric_checkpoint is None:
        raise ValueError("--metric-checkpoint is required for learned metric cost modes")
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "eval":
        run_closed_loop(args)
    else:
        run_ranking(args)


if __name__ == "__main__":
    main()
