#!/usr/bin/env python3
"""Evaluate extra TwoRoom terminal metrics in closed loop or SCSA ranking mode."""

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
import pandas as pd
import stable_pretraining as spt
import torch
from omegaconf import OmegaConf
from torchvision import tv_tensors
from torchvision.transforms import v2 as transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (
    REPO_ROOT / "third_party" / "stable-worldmodel",
    REPO_ROOT / "third_party" / "le-wm",
    REPO_ROOT,
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import stable_worldmodel as swm  # noqa: E402
from scripts.analysis.run_tworoom_oracle_cost_eval import (  # noqa: E402
    PairDistanceHead,
    TwoRoomGeometryCostModel,
    broadcast_time,
    classify_failure,
    default_geometry,
    dataset_h5_path,
    img_transform,
    last_proprio,
    make_dataset,
    make_process,
    near_wall,
    pair_features,
    read_manifest,
    read_rows,
    resolve_cache_dir,
    room_of,
    set_env_states,
    standardize_cost,
    update_world_infos,
    validate_dataset_size,
    validate_manifest_alignment,
)


def transform_pixels(pixels_hwc: np.ndarray, transform: Any, device: str) -> torch.Tensor:
    pixels_chw = np.transpose(pixels_hwc, (0, 3, 1, 2))
    pixels_t = torch.stack([transform(tv_tensors.Image(x)) for x in pixels_chw], dim=0)
    return pixels_t.unsqueeze(1).to(device)


def transform_vector(x: np.ndarray, scaler: Any, device: str) -> torch.Tensor:
    x2 = scaler.transform(x.astype(np.float32))
    return torch.as_tensor(x2, dtype=torch.float32, device=device).unsqueeze(1)


def expand_for_candidates(info: dict[str, torch.Tensor], num_candidates: int) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in info.items():
        out[key] = value.unsqueeze(1).expand(1, num_candidates, *value.shape[1:]).clone()
    return out


def clone_info(info: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in info.items()}


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    return pearson(xr, yr)


def best_index(cost: np.ndarray) -> int:
    return int(np.nanargmin(cost))


def rank_percentile(cost: np.ndarray, index: int) -> float:
    order = np.argsort(cost)
    rank = int(np.where(order == index)[0][0])
    return float(100.0 * rank / max(len(cost) - 1, 1))


def load_pair_head_checkpoint(path: Path, device: str) -> tuple[PairDistanceHead, float, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    head = PairDistanceHead(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 256)),
    ).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    head.eval()
    head.requires_grad_(False)
    return head, float(checkpoint.get("target_scale", 1.0)), checkpoint


def metric_checkpoint_type(checkpoint: dict[str, Any]) -> str:
    metric_type = str(checkpoint.get("type", ""))
    if not metric_type and "state_dict" in checkpoint:
        return "pair_head_regression"
    return metric_type


class ExtraMetricCostModel(TwoRoomGeometryCostModel):
    def __init__(self, *args: Any, metric_checkpoint: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.metric_checkpoint = metric_checkpoint or {}
        self.extra_head: PairDistanceHead | None = None
        metric_type = metric_checkpoint_type(self.metric_checkpoint)
        if metric_type in {"ranking_head", "pair_head_regression"}:
            self.extra_head = PairDistanceHead(
                input_dim=int(self.metric_checkpoint["input_dim"]),
                hidden_dim=int(self.metric_checkpoint.get("hidden_dim", 256)),
            )
            self.extra_head.load_state_dict(self.metric_checkpoint["state_dict"])
            self.extra_head.eval()
            self.extra_head.requires_grad_(False)

    def to(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        module = super().to(*args, **kwargs)
        if self.extra_head is not None:
            self.extra_head.to(*args, **kwargs)
        return module

    def _pair_embeddings(
        self, info_dict: dict[str, torch.Tensor], action_candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.latent_model is None:
            raise ValueError("--policy is required for learned metric cost modes")
        device = next(self.latent_model.parameters()).device
        info = {k: v.to(device) if torch.is_tensor(v) else v for k, v in info_dict.items()}
        candidates = action_candidates.to(device)

        goal = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        goal.pop("action", None)
        encoded_goal = self.latent_model.encode(goal)
        goal_emb = encoded_goal["emb"][:, -1].unsqueeze(1)
        rolled = self.latent_model.rollout(info, candidates)
        final_emb = rolled["predicted_emb"][:, :, -1, :]
        return final_emb, goal_emb.expand_as(final_emb)

    def extra_metric_cost(self, info_dict: dict[str, torch.Tensor], action_candidates: torch.Tensor) -> torch.Tensor:
        metric_type = metric_checkpoint_type(self.metric_checkpoint)
        final_emb, goal_emb = self._pair_embeddings(info_dict, action_candidates)
        delta = final_emb - goal_emb
        target_scale = float(self.metric_checkpoint.get("target_scale", 1.0))
        if metric_type == "linear_absdiff":
            weight = torch.as_tensor(self.metric_checkpoint["weight"], dtype=final_emb.dtype, device=final_emb.device)
            bias = torch.as_tensor(float(self.metric_checkpoint.get("bias", 0.0)), dtype=final_emb.dtype, device=final_emb.device)
            return (torch.abs(delta) @ weight + bias).clamp_min(0.0) * target_scale
        if metric_type == "mahalanobis_diag":
            weight = torch.as_tensor(self.metric_checkpoint["weight"], dtype=final_emb.dtype, device=final_emb.device)
            bias = torch.as_tensor(float(self.metric_checkpoint.get("bias", 0.0)), dtype=final_emb.dtype, device=final_emb.device)
            std = torch.as_tensor(self.metric_checkpoint["latent_std"], dtype=final_emb.dtype, device=final_emb.device).clamp_min(1e-6)
            return ((delta / std).square() @ weight + bias).clamp_min(0.0) * target_scale
        if metric_type in {"ranking_head", "pair_head_regression"}:
            if self.extra_head is None:
                raise ValueError("metric checkpoint did not load an MLP head")
            feats = pair_features(final_emb, goal_emb)
            pred = self.extra_head(feats.reshape(-1, feats.shape[-1])).reshape(final_emb.shape[:2])
            return pred * target_scale
        raise ValueError(f"unsupported metric checkpoint type: {metric_type!r}")

    @torch.inference_mode()
    def get_cost(self, info_dict: dict[str, torch.Tensor], action_candidates: torch.Tensor) -> torch.Tensor:
        if self.cost_mode in {"linear-metric", "mahalanobis-metric", "ranking-head", "extra-pair-head"}:
            return self.extra_metric_cost(dict(info_dict), action_candidates)
        if self.cost_mode in {
            "latent-plus-linear-metric",
            "latent-plus-mahalanobis-metric",
            "latent-plus-ranking-head",
            "latent-plus-extra-pair-head",
        }:
            if self.latent_model is None:
                raise ValueError("--policy is required for hybrid metric cost modes")
            latent_cost = self.latent_model.get_cost(dict(info_dict), action_candidates)
            extra_cost = self.extra_metric_cost(dict(info_dict), action_candidates)
            return standardize_cost(latent_cost) + self.hybrid_weight * standardize_cost(extra_cost)
        return super().get_cost(info_dict, action_candidates)


def load_metric_checkpoint(args: argparse.Namespace, device: str) -> dict[str, Any] | None:
    if args.metric_checkpoint is None:
        return None
    return torch.load(args.metric_checkpoint, map_location=device, weights_only=False)


def build_policy(args: argparse.Namespace, dataset: Any, geom: Any):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    process = make_process(dataset)
    uses_latent_rollout = args.cost_mode in {
        "latent",
        "standardized-latent",
        "decoded-euclidean",
        "decoded-geodesic",
        "latent-plus-decoded-euclidean",
        "latent-plus-decoded-geodesic",
        "xy-rowspace-latent",
        "xy-residual-latent",
        "pair-head",
        "latent-plus-pair-head",
        "linear-metric",
        "mahalanobis-metric",
        "ranking-head",
        "extra-pair-head",
        "latent-plus-linear-metric",
        "latent-plus-mahalanobis-metric",
        "latent-plus-ranking-head",
        "latent-plus-extra-pair-head",
    }
    latent_model = None
    if uses_latent_rollout:
        latent_model = swm.policy.AutoCostModel(args.policy)
        latent_model = latent_model.to(device)
        latent_model.eval()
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
            raise ValueError("--latent-stats is required for standardized-latent")
        with np.load(args.latent_stats) as data:
            latent_stats = {"mean": data["mean"], "std": data["std"]}

    pair_head = None
    pair_head_scale = 1.0
    if args.cost_mode in {"pair-head", "latent-plus-pair-head"}:
        if args.pair_head is None:
            raise ValueError("--pair-head is required")
        pair_head, pair_head_scale, _ = load_pair_head_checkpoint(args.pair_head, device)

    metric_checkpoint = load_metric_checkpoint(args, device)
    model = ExtraMetricCostModel(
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
        metric_checkpoint=metric_checkpoint,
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
    return policy, model, process, device


def load_eval_context(args: argparse.Namespace):
    rows = read_manifest(args.manifest, args.limit)
    dataset_name = rows[0].get("dataset_name") or args.dataset_name
    cache_dir = resolve_cache_dir(args.cache_dir)
    dataset = make_dataset(dataset_name, args.cache_dir)
    actual_dataset_rows = validate_dataset_size(dataset, args.expected_dataset_rows)
    geom = default_geometry()
    start_rows = [int(r["start_row"]) for r in rows]
    goal_rows = [int(r["goal_row"]) for r in rows]
    start_pixels = read_rows(dataset, start_rows, "pixels")
    goal_pixels = read_rows(dataset, goal_rows, "pixels")
    start_proprio = read_rows(dataset, start_rows, "proprio").astype(np.float32)
    goal_proprio = read_rows(dataset, goal_rows, "proprio").astype(np.float32)
    start_action = read_rows(dataset, start_rows, "action").astype(np.float32)
    validate_manifest_alignment(rows, start_proprio, goal_proprio, cache_dir, args.manifest_position_tolerance)
    return rows, dataset, actual_dataset_rows, geom, start_pixels, goal_pixels, start_proprio, goal_proprio, start_action, cache_dir


def run_closed_loop(args: argparse.Namespace) -> None:
    (
        rows,
        dataset,
        actual_dataset_rows,
        geom,
        start_pixels,
        goal_pixels,
        start_proprio,
        goal_proprio,
        start_action,
        cache_dir,
    ) = load_eval_context(args)
    n = len(rows)
    cfg_world = {
        "env_name": "swm/TwoRoom-v1",
        "num_envs": n,
        "max_episode_steps": 2 * args.eval_budget,
        "history_size": 1,
        "frame_skip": 1,
    }
    world = swm.World(**cfg_world, image_shape=(args.img_size, args.img_size), verbose=0)
    policy, _, _, device = build_policy(args, dataset, geom)
    world.set_policy(policy)
    world.reset(seed=[args.eval_seed + i for i in range(n)], options=[{} for _ in range(n)])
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
                "pair_head": str(args.pair_head) if args.pair_head else "",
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
    success_rate = float(np.mean(successes) * 100.0)
    summary = {
        "success_rate": success_rate,
        "mean_final_distance_to_target": float(np.mean(final_dist)),
        "median_final_distance_to_target": float(np.median(final_dist)),
        "num_eval": n,
        "evaluation_time_total_sec": elapsed,
        "manifest": str(args.manifest),
        "dataset_cache_dir": str(cache_dir),
        "dataset_h5_path": dataset_h5_path(dataset),
        "dataset_num_rows": actual_dataset_rows,
        "policy": args.policy,
        "pair_head": str(args.pair_head) if args.pair_head else "",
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
        start_pixels,
        goal_pixels,
        start_proprio,
        goal_proprio,
        start_action,
        cache_dir,
    ) = load_eval_context(args)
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
    summary.insert(0, "cost_mode", args.cost_mode)
    summary.insert(1, "num_eval", len(df))
    summary.to_csv(args.output_dir / "candidate_ranking_summary.csv", index=False)
    by_cross = df.groupby("cross_wall")[metric_cols].mean()
    by_cross.to_csv(args.output_dir / "candidate_ranking_by_cross_wall.csv")
    meta = {
        "mode": "rank",
        "manifest": str(args.manifest),
        "policy": args.policy,
        "pair_head": str(args.pair_head) if args.pair_head else "",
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
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument(
        "--cost-mode",
        required=True,
        choices=[
            "latent",
            "standardized-latent",
            "decoded-euclidean",
            "decoded-geodesic",
            "latent-plus-decoded-euclidean",
            "latent-plus-decoded-geodesic",
            "xy-rowspace-latent",
            "xy-residual-latent",
            "pair-head",
            "latent-plus-pair-head",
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
    parser.add_argument("--limit", type=int)
    parser.add_argument("--xy-probe", type=Path)
    parser.add_argument("--latent-stats", type=Path)
    parser.add_argument("--pair-head", type=Path)
    parser.add_argument("--metric-checkpoint", type=Path)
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "eval":
        run_closed_loop(args)
    else:
        run_ranking(args)


if __name__ == "__main__":
    main()
