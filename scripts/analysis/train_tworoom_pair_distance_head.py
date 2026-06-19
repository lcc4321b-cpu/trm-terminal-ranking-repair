#!/usr/bin/env python3
"""Train a pairwise latent distance head for distance diagnostics."""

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
import stable_pretraining as spt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as transforms


REPO_ROOT = Path(__file__).resolve().parents[2]
STABLE_WM = REPO_ROOT / "third_party" / "stable-worldmodel"
LEWM = REPO_ROOT / "third_party" / "le-wm"
for path in (STABLE_WM, LEWM, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import stable_worldmodel as swm  # noqa: E402
from scripts.analysis.tworoom_topology_labels import default_geometry, label_pair  # noqa: E402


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


def img_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def resolve_cache_dir(cache_dir: Path | None) -> Path:
    return cache_dir or Path(swm.data.utils.get_cache_dir())


def parse_label_keys(label_key: str) -> list[str]:
    keys = [key.strip() for key in label_key.split(",") if key.strip()]
    if not keys:
        raise ValueError("--label-key must name at least one dataset column")
    return keys


def make_dataset(dataset_name: str, cache_dir: Path | None, base_key: str, label_keys: list[str]):
    keys_to_cache = [base_key]
    for key in label_keys:
        if key not in keys_to_cache:
            keys_to_cache.append(key)
    return swm.data.HDF5Dataset(dataset_name, keys_to_cache=keys_to_cache, cache_dir=resolve_cache_dir(cache_dir))


def read_rows(dataset: Any, row_indices: np.ndarray, key: str) -> np.ndarray:
    dataset._open()
    return np.stack([dataset.h5_file[key][int(idx)] for idx in row_indices], axis=0)


def read_label_rows(dataset: Any, row_indices: np.ndarray, label_keys: list[str]) -> np.ndarray:
    parts = []
    for key in label_keys:
        values = read_rows(dataset, row_indices, key).astype(np.float32)
        if values.ndim == 1:
            values = values[:, None]
        parts.append(values)
    return np.concatenate(parts, axis=1)


def dataset_num_rows(dataset: Any, key: str = "proprio") -> int:
    dataset._open()
    return int(dataset.h5_file[key].shape[0])


def dataset_array(dataset: Any, key: str) -> np.ndarray:
    dataset._open()
    return np.asarray(dataset.h5_file[key])


def episode_col_name(dataset: Any) -> str:
    dataset._open()
    if "episode_idx" in dataset.h5_file:
        return "episode_idx"
    if "ep_idx" in dataset.h5_file:
        return "ep_idx"
    raise KeyError("dataset must contain either episode_idx or ep_idx")


def read_manifest_exclusions(path: Path | None) -> dict[str, set[int]]:
    out = {
        "rows": set(),
        "episodes": set(),
        "start_rows": set(),
        "goal_rows": set(),
        "start_episodes": set(),
        "goal_episodes": set(),
    }
    if path is None:
        return out
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for col, key in [
                ("start_row", "start_rows"),
                ("goal_row", "goal_rows"),
                ("start_episode_idx", "start_episodes"),
                ("goal_episode_idx", "goal_episodes"),
            ]:
                value = row.get(col)
                if value not in (None, ""):
                    out[key].add(int(float(value)))
    out["rows"] = set(out["start_rows"]) | set(out["goal_rows"])
    out["episodes"] = set(out["start_episodes"]) | set(out["goal_episodes"])
    return out


def encode_rows(
    model: torch.nn.Module,
    dataset: Any,
    rows: np.ndarray,
    batch_size: int,
    device: str,
    transform: Any,
    label_keys: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        pixels = read_rows(dataset, batch_rows, "pixels")
        label_values = read_label_rows(dataset, batch_rows, label_keys)
        pixels_chw = np.transpose(pixels, (0, 3, 1, 2))
        pixels_t = torch.stack([transform(tv_tensors.Image(x)) for x in pixels_chw], dim=0).unsqueeze(1).to(device)
        with torch.inference_mode():
            info = model.encode({"pixels": pixels_t})
            emb = info["emb"][:, -1].detach().cpu().numpy().astype(np.float32)
        embeddings.append(emb)
        labels.append(label_values)
    return np.concatenate(embeddings, axis=0), np.concatenate(labels, axis=0)


def wrapped_angle_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.abs(a - b)
    return np.minimum(diff, 2.0 * np.pi - diff)


def make_pairs(
    emb: np.ndarray,
    label_values: np.ndarray,
    ep_idx: np.ndarray,
    step_idx: np.ndarray,
    num_pairs: int,
    seed: int,
    target: str,
    scale: float,
    angle_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if target == "temporal":
        groups: dict[int, list[int]] = {}
        for i, ep in enumerate(ep_idx):
            groups.setdefault(int(ep), []).append(i)
        valid_groups = [np.asarray(v, dtype=np.int64) for v in groups.values() if len(v) >= 2]
        if not valid_groups:
            raise ValueError("target=temporal requires at least one sampled episode with two rows")
        ia = np.empty(num_pairs, dtype=np.int64)
        ib = np.empty(num_pairs, dtype=np.int64)
        group_ids = rng.integers(0, len(valid_groups), size=num_pairs)
        for i, group_id in enumerate(group_ids):
            pair = rng.choice(valid_groups[int(group_id)], size=2, replace=False)
            ia[i], ib[i] = int(pair[0]), int(pair[1])
    else:
        ia = rng.integers(0, len(emb), size=num_pairs)
        ib = rng.integers(0, len(emb), size=num_pairs)

    feats = np.concatenate(
        [emb[ia], emb[ib], emb[ia] - emb[ib], np.abs(emb[ia] - emb[ib])],
        axis=1,
    ).astype(np.float32)
    labels = []
    if target == "temporal":
        labels = np.abs(step_idx[ia].astype(np.float32) - step_idx[ib].astype(np.float32)).tolist()
    elif target == "pusht-task":
        if label_values.shape[1] < 5:
            raise ValueError("target=pusht-task requires a label key with at least 5 dimensions")
        pos_diff = np.linalg.norm(label_values[ia, :4] - label_values[ib, :4], axis=1)
        angle_diff = wrapped_angle_abs_diff(label_values[ia, 4], label_values[ib, 4])
        labels = np.sqrt(np.square(pos_diff) + np.square(float(angle_scale) * angle_diff)).tolist()
    elif target == "cube-task":
        if label_values.shape[1] < 4:
            raise ValueError("target=cube-task requires position columns plus a yaw column")
        pos_diff = np.linalg.norm(label_values[ia, :3] - label_values[ib, :3], axis=1)
        yaw_diff = wrapped_angle_abs_diff(label_values[ia, 3], label_values[ib, 3])
        labels = np.sqrt(np.square(pos_diff) + np.square(float(angle_scale) * yaw_diff)).tolist()
    elif target == "angular-euclidean":
        labels = np.linalg.norm(wrapped_angle_abs_diff(label_values[ia], label_values[ib]), axis=1).tolist()
    elif target in {"euclidean", "task-state"}:
        for a, b in zip(label_values[ia], label_values[ib]):
            labels.append(float(np.linalg.norm(a - b)))
    else:
        geom = default_geometry()
        for a, b in zip(label_values[ia], label_values[ib]):
            if target == "geodesic":
                labels.append(float(label_pair(a, b, geom)["approx_geodesic_distance"]))
            else:
                raise ValueError(f"unknown target: {target}")
    y = (np.asarray(labels, dtype=np.float32) / scale).astype(np.float32)
    return feats, y


def sample_temporal_row_pairs(
    dataset: Any,
    num_pairs: int,
    seed: int,
    min_delta: int,
    max_delta: int,
    excluded_episodes: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ep_len = dataset_array(dataset, "ep_len").astype(np.int64)
    ep_offset = dataset_array(dataset, "ep_offset").astype(np.int64)
    valid = np.flatnonzero(ep_len > min_delta)
    if excluded_episodes:
        keep = np.asarray([int(ep) not in excluded_episodes for ep in valid], dtype=bool)
        valid = valid[keep]
    if len(valid) == 0:
        raise ValueError(f"no episodes are long enough for min_delta={min_delta}")

    row_a = np.empty(num_pairs, dtype=np.int64)
    row_b = np.empty(num_pairs, dtype=np.int64)
    labels = np.empty(num_pairs, dtype=np.float32)
    for i in range(num_pairs):
        ep = int(valid[rng.integers(0, len(valid))])
        hi_delta = int(ep_len[ep] - 1)
        if max_delta > 0:
            hi_delta = min(hi_delta, int(max_delta))
        if hi_delta < min_delta:
            raise ValueError(f"episode {ep} has no valid temporal delta")
        delta = int(rng.integers(min_delta, hi_delta + 1))
        start = int(rng.integers(0, int(ep_len[ep]) - delta))
        if bool(rng.integers(0, 2)):
            row_a[i] = int(ep_offset[ep] + start)
            row_b[i] = int(ep_offset[ep] + start + delta)
        else:
            row_a[i] = int(ep_offset[ep] + start + delta)
            row_b[i] = int(ep_offset[ep] + start)
        labels[i] = float(delta)
    return row_a, row_b, labels


def pair_features_np(emb: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [emb[ia], emb[ib], emb[ia] - emb[ib], np.abs(emb[ia] - emb[ib])],
        axis=1,
    ).astype(np.float32)


def make_balanced_temporal_pairs(
    model: torch.nn.Module,
    dataset: Any,
    args: argparse.Namespace,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, dict[str, Any]]:
    exclusions = read_manifest_exclusions(args.exclude_manifest)
    excluded_episodes = exclusions["episodes"] if args.exclude_manifest_mode == "episodes" else set()
    train_a, train_b, train_y = sample_temporal_row_pairs(
        dataset,
        args.train_pairs,
        args.seed + 1,
        args.temporal_min_delta,
        args.temporal_max_delta,
        excluded_episodes,
    )
    val_a, val_b, val_y = sample_temporal_row_pairs(
        dataset,
        args.val_pairs,
        args.seed + 2,
        args.temporal_min_delta,
        args.temporal_max_delta,
        excluded_episodes,
    )
    all_pair_rows = np.concatenate([train_a, train_b, val_a, val_b])
    unique_rows, inv = np.unique(all_pair_rows, return_inverse=True)
    row_overlap = set(map(int, unique_rows.tolist())) & exclusions["rows"]
    ep_overlap: set[int] = set()
    if exclusions["episodes"]:
        ep_offset = dataset_array(dataset, "ep_offset").astype(np.int64)
        ep_len = dataset_array(dataset, "ep_len").astype(np.int64)
        for ep in exclusions["episodes"]:
            if 0 <= int(ep) < len(ep_offset):
                lo = int(ep_offset[int(ep)])
                hi = lo + int(ep_len[int(ep)])
                if np.any((unique_rows >= lo) & (unique_rows < hi)):
                    ep_overlap.add(int(ep))
    emb, _ = encode_rows(
        model,
        dataset,
        unique_rows,
        args.encode_batch_size,
        device,
        img_transform(args.img_size),
        [args.base_key],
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
    diagnostics = {
        "exclude_manifest": str(args.exclude_manifest) if args.exclude_manifest else "",
        "exclude_manifest_mode": args.exclude_manifest_mode,
        "excluded_manifest_rows": len(exclusions["rows"]),
        "excluded_start_rows": len(exclusions["start_rows"]),
        "excluded_goal_rows": len(exclusions["goal_rows"]),
        "excluded_manifest_episodes": len(exclusions["episodes"]),
        "excluded_start_episodes": len(exclusions["start_episodes"]),
        "excluded_goal_episodes": len(exclusions["goal_episodes"]),
        "unique_pair_rows": int(len(unique_rows)),
        "unique_pair_rows_overlapping_manifest_rows": len(row_overlap),
        "unique_pair_rows_overlapping_manifest_episodes": len(ep_overlap),
        "train_temporal_delta_mean": float(np.mean(train_y)),
        "val_temporal_delta_mean": float(np.mean(val_y)),
        "train_temporal_delta_min": float(np.min(train_y)),
        "train_temporal_delta_max": float(np.max(train_y)),
        "val_temporal_delta_min": float(np.min(val_y)),
        "val_temporal_delta_max": float(np.max(val_y)),
    }
    return x_train, y_train, x_val, y_val, int(len(unique_rows)), int(emb.shape[1]), diagnostics


def rmse(pred: np.ndarray, target: np.ndarray, scale: float) -> float:
    return float(np.sqrt(np.mean(np.square((pred - target) * scale))))


def run(args: argparse.Namespace) -> None:
    start_time = time.time()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    label_keys = parse_label_keys(args.label_key)
    dataset = make_dataset(args.dataset_name, args.cache_dir, args.base_key, label_keys)
    n_rows = dataset_num_rows(dataset, args.base_key)
    rng = np.random.default_rng(args.seed)
    sample_n = min(args.sample_rows, n_rows)
    rows = rng.choice(n_rows, size=sample_n, replace=False)

    model = swm.policy.AutoCostModel(args.policy).to(device)
    model.eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    if args.pair_sampling == "balanced-temporal":
        if args.target != "temporal":
            raise ValueError("--pair-sampling balanced-temporal requires --target temporal")
        x_train, y_train, x_val, y_val, sample_n, embedding_dim, sampling_diagnostics = make_balanced_temporal_pairs(
            model,
            dataset,
            args,
            device,
        )
    else:
        sampling_diagnostics = {}
        emb, label_values = encode_rows(
            model,
            dataset,
            rows,
            args.encode_batch_size,
            device,
            img_transform(args.img_size),
            label_keys,
        )
        ep_idx = read_rows(dataset, rows, episode_col_name(dataset)).astype(np.int64)
        step_idx = read_rows(dataset, rows, "step_idx").astype(np.int64)
        x_train, y_train = make_pairs(
            emb,
            label_values,
            ep_idx,
            step_idx,
            args.train_pairs,
            args.seed + 1,
            args.target,
            args.target_scale,
            args.angle_scale,
        )
        x_val, y_val = make_pairs(
            emb,
            label_values,
            ep_idx,
            step_idx,
            args.val_pairs,
            args.seed + 2,
            args.target,
            args.target_scale,
            args.angle_scale,
        )
        embedding_dim = int(emb.shape[1])

    if args.shuffle_train_labels:
        shuffle_rng = np.random.default_rng(args.seed + 1000003)
        y_train = shuffle_rng.permutation(y_train).astype(np.float32)

    head = PairDistanceHead(input_dim=x_train.shape[1], hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.train_batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_x = torch.from_numpy(x_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)
    best_state = None
    best_val = float("inf")
    history = []
    for epoch in range(args.epochs):
        head.train()
        losses = []
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            pred = head(bx)
            loss = torch.nn.functional.smooth_l1_loss(pred, by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        head.eval()
        with torch.inference_mode():
            val_pred = head(val_x)
            val_loss = torch.nn.functional.smooth_l1_loss(val_pred, val_y)
            val_rmse = rmse(val_pred.detach().cpu().numpy(), y_val, args.target_scale)
        entry = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "val_loss": float(val_loss.detach().cpu()),
            "val_rmse": val_rmse,
        }
        history.append(entry)
        if entry["val_loss"] < best_val:
            best_val = entry["val_loss"]
            best_state = {k: v.detach().cpu() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    head_path = args.output_dir / "pair_distance_head.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "input_dim": int(x_train.shape[1]),
            "embedding_dim": embedding_dim,
            "hidden_dim": args.hidden_dim,
            "target": args.target,
            "target_scale": args.target_scale,
            "base_key": args.base_key,
            "label_key": args.label_key,
            "label_keys": label_keys,
            "angle_scale": args.angle_scale,
            "feature_type": "concat_a_b_diff_absdiff",
        },
        head_path,
    )
    summary = {
        "policy": args.policy,
        "dataset_name": args.dataset_name,
        "cache_dir": str(resolve_cache_dir(args.cache_dir)),
        "dataset_num_rows": n_rows,
        "sample_rows": int(sample_n),
        "train_pairs": args.train_pairs,
        "val_pairs": args.val_pairs,
        "target": args.target,
        "target_scale": args.target_scale,
        "label_key": args.label_key,
        "label_keys": label_keys,
        "base_key": args.base_key,
        "angle_scale": args.angle_scale,
        "pair_sampling": args.pair_sampling,
        "shuffle_train_labels": bool(args.shuffle_train_labels),
        "temporal_min_delta": args.temporal_min_delta,
        "temporal_max_delta": args.temporal_max_delta,
        "sampling_diagnostics": sampling_diagnostics,
        "embedding_dim": embedding_dim,
        "input_dim": int(x_train.shape[1]),
        "best_val_loss": float(best_val),
        "best_val_rmse": float(min(h["val_rmse"] for h in history)),
        "elapsed_sec": time.time() - start_time,
        "head_path": str(head_path),
        "history": history,
    }
    with (args.output_dir / "pair_distance_head_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="tworoom")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--target",
        choices=["geodesic", "euclidean", "task-state", "angular-euclidean", "cube-task", "temporal", "pusht-task"],
        default="geodesic",
    )
    parser.add_argument("--target-scale", type=float, default=224.0)
    parser.add_argument("--base-key", default="proprio")
    parser.add_argument("--label-key", default="proprio")
    parser.add_argument("--angle-scale", type=float, default=57.29577951308232)
    parser.add_argument("--pair-sampling", choices=["sampled-rows", "balanced-temporal"], default="sampled-rows")
    parser.add_argument("--temporal-min-delta", type=int, default=1)
    parser.add_argument("--temporal-max-delta", type=int, default=0)
    parser.add_argument("--exclude-manifest", type=Path)
    parser.add_argument("--exclude-manifest-mode", choices=["none", "episodes"], default="none")
    parser.add_argument("--shuffle-train-labels", action="store_true")
    parser.add_argument("--sample-rows", type=int, default=20000)
    parser.add_argument("--train-pairs", type=int, default=100000)
    parser.add_argument("--val-pairs", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-batch-size", type=int, default=1024)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
