#!/usr/bin/env python3
"""Train post-hoc TwoRoom metric baselines on controlled coverage splits."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (
    REPO_ROOT / "third_party" / "stable-worldmodel",
    REPO_ROOT / "third_party" / "le-wm",
    REPO_ROOT,
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import stable_worldmodel as swm  # noqa: E402
from scripts.analysis.train_tworoom_pair_distance_head import (  # noqa: E402
    PairDistanceHead,
    dataset_array,
    dataset_num_rows,
    encode_rows,
    img_transform,
    make_dataset,
    pair_features_np,
    read_rows,
    resolve_cache_dir,
)
from scripts.analysis.tworoom_topology_labels import default_geometry, label_pair, nearest_door_distance  # noqa: E402


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(np.asarray(x)), rankdata(np.asarray(y)))


def rmse(pred: np.ndarray, target: np.ndarray, scale: float) -> float:
    return float(np.sqrt(np.mean(np.square((pred - target) * scale))))


def row_pool_for_coverage(
    labels: np.ndarray,
    coverage: str,
    sample_rows: int,
    seed: int,
    door_far_threshold: float,
    door_near_threshold: float,
) -> np.ndarray:
    geom = default_geometry()
    xy = labels[:, :2].astype(np.float32)
    valid = (
        np.isfinite(xy).all(axis=1)
        & (xy[:, 0] >= geom.movement_min)
        & (xy[:, 0] <= geom.movement_max)
        & (xy[:, 1] >= geom.movement_min)
        & (xy[:, 1] <= geom.movement_max)
    )
    valid_idx = np.flatnonzero(valid).astype(np.int64)
    if coverage == "doorway-rare":
        distances = vectorized_nearest_door_distance(xy[valid_idx], geom)
        mask = distances >= door_far_threshold
        valid_idx = valid_idx[mask]
    elif coverage == "doorway-rich":
        distances = vectorized_nearest_door_distance(xy[valid_idx], geom)
        mask = distances <= door_near_threshold
        valid_idx = valid_idx[mask]
    elif coverage == "doorway-balanced":
        distances = vectorized_nearest_door_distance(xy[valid_idx], geom)
        near_idx = valid_idx[distances <= door_near_threshold]
        far_idx = valid_idx[distances > door_near_threshold]
        if len(near_idx) == 0 or len(far_idx) == 0:
            raise ValueError(
                "doorway-balanced requires both near-door and non-near-door rows; "
                f"near={len(near_idx)}, far={len(far_idx)}, threshold={door_near_threshold}"
            )
        rng = np.random.default_rng(seed)
        near_n = min(len(near_idx), sample_rows // 2)
        far_n = min(len(far_idx), sample_rows - near_n)
        near_pick = rng.choice(near_idx, size=near_n, replace=False)
        far_pick = rng.choice(far_idx, size=far_n, replace=False)
        valid_idx = np.concatenate([near_pick, far_pick]).astype(np.int64)
        rng.shuffle(valid_idx)

    if len(valid_idx) == 0:
        raise ValueError(f"coverage={coverage} produced an empty row pool")
    rng = np.random.default_rng(seed)
    if len(valid_idx) > sample_rows:
        valid_idx = rng.choice(valid_idx, size=sample_rows, replace=False)
    return np.asarray(valid_idx, dtype=np.int64)


def vectorized_nearest_door_distance(xy: np.ndarray, geom: Any) -> np.ndarray:
    distances = []
    for door in geom.door_points():
        door_xy = np.asarray(door, dtype=np.float32)[None, :]
        distances.append(np.linalg.norm(xy - door_xy, axis=1))
    if not distances:
        return np.full(len(xy), np.inf, dtype=np.float32)
    return np.min(np.stack(distances, axis=1), axis=1)


def pair_ok(labels: np.ndarray, i: int, j: int, coverage: str) -> tuple[bool, float, dict[str, Any]]:
    geom = default_geometry()
    rec = label_pair(labels[i, :2], labels[j, :2], geom)
    if int(rec["start_valid"]) != 1 or int(rec["goal_valid"]) != 1:
        return False, 0.0, rec
    if rec["start_room"] in {"door", "wall"} or rec["goal_room"] in {"door", "wall"}:
        return False, 0.0, rec
    if coverage == "same-room" and int(rec["same_room"]) != 1:
        return False, 0.0, rec
    if coverage == "cross-wall" and int(rec["cross_wall"]) != 1:
        return False, 0.0, rec
    return True, float(rec["approx_geodesic_distance"]), rec


def sample_pairs(
    labels: np.ndarray,
    row_pool: np.ndarray,
    num_pairs: int,
    seed: int,
    coverage: str,
    mixed_cross_fraction: float,
    door_near_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    ia = np.empty(num_pairs, dtype=np.int64)
    ib = np.empty(num_pairs, dtype=np.int64)
    y = np.empty(num_pairs, dtype=np.float32)
    counts = {"same_room": 0, "cross_wall": 0, "door_required": 0, "near_door_endpoint": 0}
    target_cross = (
        int(round(num_pairs * mixed_cross_fraction))
        if coverage in {"mixed", "doorway-balanced"}
        else None
    )
    attempts = 0
    max_attempts = max(num_pairs * 300, 10000)
    n = 0
    while n < num_pairs and attempts < max_attempts:
        attempts += 1
        a, b = rng.choice(row_pool, size=2, replace=False)
        ok, dist, rec = pair_ok(labels, int(a), int(b), coverage)
        if not ok:
            continue
        if coverage in {"mixed", "doorway-balanced"}:
            is_cross = int(rec["cross_wall"]) == 1
            if n < target_cross and not is_cross:
                continue
            if n >= target_cross and is_cross:
                continue
        has_near_endpoint = (
            min(float(rec["start_to_door_distance"]), float(rec["goal_to_door_distance"]))
            <= door_near_threshold
        )
        if coverage == "doorway-balanced":
            want_near_endpoint = (n % 2) == 0
            if want_near_endpoint and not has_near_endpoint:
                continue
            if not want_near_endpoint and has_near_endpoint:
                continue
        ia[n] = int(a)
        ib[n] = int(b)
        y[n] = dist
        counts["same_room"] += int(rec["same_room"])
        counts["cross_wall"] += int(rec["cross_wall"])
        counts["door_required"] += int(rec["door_required"])
        counts["near_door_endpoint"] += int(has_near_endpoint)
        n += 1
    if n < num_pairs:
        raise RuntimeError(
            f"could only sample {n}/{num_pairs} pairs for coverage={coverage}; "
            f"attempts={attempts}, row_pool={len(row_pool)}"
        )
    return ia, ib, y, {"attempts": attempts, **counts}


def fit_linear_absdiff(x: np.ndarray, y: np.ndarray, ridge: float) -> dict[str, np.ndarray | float]:
    x_aug = np.concatenate([x, np.ones((len(x), 1), dtype=np.float32)], axis=1)
    reg = ridge * np.eye(x_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
    return {"weight": coef[:-1].astype(np.float32), "bias": float(coef[-1])}


def fit_mahalanobis_diag(delta_sq: np.ndarray, y: np.ndarray, ridge: float) -> dict[str, np.ndarray | float]:
    x_aug = np.concatenate([delta_sq, np.ones((len(delta_sq), 1), dtype=np.float32)], axis=1)
    reg = ridge * np.eye(x_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
    weight = np.maximum(coef[:-1], 0.0).astype(np.float32)
    return {"weight": weight, "bias": float(coef[-1])}


def train_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    args: argparse.Namespace,
    objective: str,
    input_dim: int,
    device: str,
) -> tuple[PairDistanceHead, list[dict[str, float]]]:
    head = PairDistanceHead(input_dim=input_dim, hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.train_batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_x = torch.from_numpy(x_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)
    best_state = None
    best_metric = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        head.train()
        losses = []
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            pred = head(bx)
            if objective == "ranking":
                perm = torch.randperm(len(by), device=device)
                sign = torch.sign(by[perm] - by)
                valid = sign != 0
                if bool(valid.any()):
                    rank_loss = F.softplus(-sign[valid] * (pred[perm][valid] - pred[valid])).mean()
                else:
                    rank_loss = pred.mean() * 0.0
                loss = rank_loss + 0.01 * F.smooth_l1_loss(pred, by)
            else:
                loss = F.smooth_l1_loss(pred, by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        head.eval()
        with torch.inference_mode():
            pred_val = head(val_x).detach().cpu().numpy()
        val_rmse = rmse(pred_val, y_val, args.target_scale)
        val_spearman = spearman(pred_val, y_val)
        entry = {
            "epoch": float(epoch + 1),
            "train_loss": float(np.mean(losses)),
            "val_rmse": float(val_rmse),
            "val_spearman": float(val_spearman),
        }
        history.append(entry)
        metric = val_rmse if objective != "ranking" else -val_spearman
        if metric < best_metric:
            best_metric = metric
            best_state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    return head, history


def evaluate_numpy_metrics(
    emb: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    y: np.ndarray,
    linear: dict[str, Any],
    maha: dict[str, Any],
    latent_mean: np.ndarray,
    latent_std: np.ndarray,
    scale: float,
) -> dict[str, float]:
    delta = emb[ia] - emb[ib]
    absdiff = np.abs(delta)
    y_scaled = y / scale
    linear_pred = absdiff @ np.asarray(linear["weight"]) + float(linear["bias"])
    maha_x = np.square((delta - 0.0) / latent_std)
    maha_pred = maha_x @ np.asarray(maha["weight"]) + float(maha["bias"])
    return {
        "linear_val_rmse": rmse(linear_pred, y_scaled, scale),
        "linear_val_spearman": spearman(linear_pred, y_scaled),
        "mahalanobis_val_rmse": rmse(maha_pred, y_scaled, scale),
        "mahalanobis_val_spearman": spearman(maha_pred, y_scaled),
    }


def run(args: argparse.Namespace) -> None:
    start = time.time()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    dataset = make_dataset(args.dataset_name, args.cache_dir, "proprio", ["proprio"])
    labels = dataset_array(dataset, "proprio").astype(np.float32)
    n_rows = dataset_num_rows(dataset, "proprio")
    row_pool = row_pool_for_coverage(
        labels,
        args.coverage,
        args.sample_rows,
        args.seed,
        args.door_far_threshold,
        args.door_near_threshold,
    )
    print(f"row_pool coverage={args.coverage} size={len(row_pool)}", flush=True)
    train_a, train_b, train_y, train_diag = sample_pairs(
        labels,
        row_pool,
        args.train_pairs,
        args.seed + 1,
        args.coverage,
        args.mixed_cross_fraction,
        args.door_near_threshold,
    )
    print(f"sampled train pairs coverage={args.coverage} diagnostics={train_diag}", flush=True)
    val_a, val_b, val_y, val_diag = sample_pairs(
        labels,
        row_pool,
        args.val_pairs,
        args.seed + 2,
        args.coverage,
        args.mixed_cross_fraction,
        args.door_near_threshold,
    )
    print(f"sampled val pairs coverage={args.coverage} diagnostics={val_diag}", flush=True)
    unique_rows, inv = np.unique(np.concatenate([train_a, train_b, val_a, val_b]), return_inverse=True)
    print(f"encoding unique_rows={len(unique_rows)} device={device}", flush=True)

    model = swm.policy.AutoCostModel(args.policy).to(device)
    model.eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    emb, _ = encode_rows(
        model,
        dataset,
        unique_rows,
        args.encode_batch_size,
        device,
        img_transform(args.img_size),
        ["proprio"],
    )

    n_train = len(train_a)
    n_val = len(val_a)
    train_ia = inv[:n_train]
    train_ib = inv[n_train : 2 * n_train]
    val_ia = inv[2 * n_train : 2 * n_train + n_val]
    val_ib = inv[2 * n_train + n_val :]
    x_train = pair_features_np(emb, train_ia, train_ib)
    x_val = pair_features_np(emb, val_ia, val_ib)
    y_train = (train_y / args.target_scale).astype(np.float32)
    y_val = (val_y / args.target_scale).astype(np.float32)

    delta_train = emb[train_ia] - emb[train_ib]
    delta_val = emb[val_ia] - emb[val_ib]
    latent_mean = emb.mean(axis=0).astype(np.float32)
    latent_std = emb.std(axis=0).clip(1e-6).astype(np.float32)
    linear = fit_linear_absdiff(np.abs(delta_train), y_train, args.ridge)
    maha = fit_mahalanobis_diag(np.square(delta_train / latent_std), y_train, args.ridge)
    numpy_metrics = evaluate_numpy_metrics(
        emb,
        val_ia,
        val_ib,
        val_y,
        linear,
        maha,
        latent_mean,
        latent_std,
        args.target_scale,
    )

    reg_head, reg_history = train_head(
        x_train,
        y_train,
        x_val,
        y_val,
        args,
        "regression",
        x_train.shape[1],
        device,
    )
    ranking_head, rank_history = train_head(
        x_train,
        y_train,
        x_val,
        y_val,
        args,
        "ranking",
        x_train.shape[1],
        device,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    linear_path = args.output_dir / "linear_metric.pt"
    maha_path = args.output_dir / "mahalanobis_metric.pt"
    pair_path = args.output_dir / "pair_distance_head.pt"
    rank_path = args.output_dir / "ranking_distance_head.pt"
    common = {
        "policy": args.policy,
        "coverage": args.coverage,
        "target": "geodesic",
        "target_scale": args.target_scale,
        "embedding_dim": int(emb.shape[1]),
        "sample_rows": int(len(row_pool)),
        "unique_encoded_rows": int(len(unique_rows)),
        "train_pairs": int(args.train_pairs),
        "val_pairs": int(args.val_pairs),
        "dataset_name": args.dataset_name,
        "cache_dir": str(resolve_cache_dir(args.cache_dir)),
    }
    torch.save(
        {
            **common,
            "type": "linear_absdiff",
            "weight": np.asarray(linear["weight"], dtype=np.float32),
            "bias": float(linear["bias"]),
        },
        linear_path,
    )
    torch.save(
        {
            **common,
            "type": "mahalanobis_diag",
            "weight": np.asarray(maha["weight"], dtype=np.float32),
            "bias": float(maha["bias"]),
            "latent_mean": latent_mean,
            "latent_std": latent_std,
        },
        maha_path,
    )
    torch.save(
        {
            **common,
            "type": "pair_head_regression",
            "state_dict": reg_head.state_dict(),
            "input_dim": int(x_train.shape[1]),
            "hidden_dim": args.hidden_dim,
            "feature_type": "concat_a_b_diff_absdiff",
        },
        pair_path,
    )
    torch.save(
        {
            **common,
            "type": "ranking_head",
            "state_dict": ranking_head.state_dict(),
            "input_dim": int(x_train.shape[1]),
            "hidden_dim": args.hidden_dim,
            "feature_type": "concat_a_b_diff_absdiff",
        },
        rank_path,
    )
    with torch.no_grad():
        val_x_t = torch.from_numpy(x_val).to(device)
        reg_pred = reg_head(val_x_t).detach().cpu().numpy()
        rank_pred = ranking_head(val_x_t).detach().cpu().numpy()
    summary = {
        **common,
        "dataset_num_rows": int(n_rows),
        "row_pool_size": int(len(row_pool)),
        "train_pair_diagnostics": train_diag,
        "val_pair_diagnostics": val_diag,
        "linear_metric_path": str(linear_path),
        "mahalanobis_metric_path": str(maha_path),
        "pair_head_path": str(pair_path),
        "ranking_head_path": str(rank_path),
        "linear_val_rmse": numpy_metrics["linear_val_rmse"],
        "linear_val_spearman": numpy_metrics["linear_val_spearman"],
        "mahalanobis_val_rmse": numpy_metrics["mahalanobis_val_rmse"],
        "mahalanobis_val_spearman": numpy_metrics["mahalanobis_val_spearman"],
        "pair_head_val_rmse": rmse(reg_pred, y_val, args.target_scale),
        "pair_head_val_spearman": spearman(reg_pred, y_val),
        "ranking_head_val_rmse": rmse(rank_pred, y_val, args.target_scale),
        "ranking_head_val_spearman": spearman(rank_pred, y_val),
        "regression_history": reg_history,
        "ranking_history": rank_history,
        "elapsed_sec": time.time() - start,
    }
    with (args.output_dir / "metric_baseline_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("history")}, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="tworoom")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--coverage",
        choices=[
            "random",
            "mixed",
            "same-room",
            "cross-wall",
            "doorway-rare",
            "doorway-rich",
            "doorway-balanced",
        ],
        default="random",
    )
    parser.add_argument("--sample-rows", type=int, default=30000)
    parser.add_argument("--train-pairs", type=int, default=100000)
    parser.add_argument("--val-pairs", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-batch-size", type=int, default=1024)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--target-scale", type=float, default=224.0)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--mixed-cross-fraction", type=float, default=0.5)
    parser.add_argument("--door-far-threshold", type=float, default=95.0)
    parser.add_argument("--door-near-threshold", type=float, default=70.0)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
