#!/usr/bin/env python3
"""Summarize hard-n100 episode-held-out temporal TRM runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


LABELS = [
    ("raw_latent", "Raw latent MSE", "none"),
    ("nooverlap_temporal", "Episode-held-out temporal TRM", "logged temporal, eval episodes excluded"),
    ("nooverlap_shuffled", "Episode-held-out shuffled", "shuffled temporal, eval episodes excluded"),
]


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r") as f:
        return json.load(f)


def read_rank(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def mean_final_distance(eval_dir: Path, summary: dict[str, Any]) -> float | None:
    direct = summary.get("mean_final_distance_to_target")
    if direct is not None:
        return float(direct)
    per_path = eval_dir / "per_episode.csv"
    if not per_path.exists() and summary.get("per_episode_csv"):
        per_path = Path(str(summary["per_episode_csv"]))
    if per_path.exists():
        per = pd.read_csv(per_path)
        if "final_distance_to_target" in per:
            return float(per["final_distance_to_target"].mean())
    return None


def collect_rows(output_dir: Path, seeds: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for label, display, supervision in LABELS:
            eval_dir = output_dir / f"seed{seed}" / f"eval_{label}"
            rank_path = output_dir / f"seed{seed}" / f"rank_{label}" / "candidate_ranking_summary.csv"
            summary = read_json(eval_dir / "summary_metrics.json")
            rank = read_rank(rank_path)
            if summary is None and rank is None:
                rows.append(
                    {
                        "seed": seed,
                        "label": label,
                        "selector": display,
                        "supervision": supervision,
                        "status": "missing",
                    }
                )
                continue
            rows.append(
                {
                    "seed": seed,
                    "label": label,
                    "selector": display,
                    "supervision": supervision,
                    "status": "ok" if summary is not None and rank is not None else "partial",
                    "success_rate": float(summary.get("success_rate")) if summary else None,
                    "closed_loop_final_distance": mean_final_distance(eval_dir, summary) if summary else None,
                    "spearman_geodesic": (
                        float(rank.get("selector_vs_oracle_geodesic_spearman"))
                        if rank and pd.notna(rank.get("selector_vs_oracle_geodesic_spearman"))
                        else None
                    ),
                    "spearman_euclidean": (
                        float(rank.get("selector_vs_oracle_euclidean_spearman"))
                        if rank and pd.notna(rank.get("selector_vs_oracle_euclidean_spearman"))
                        else None
                    ),
                    "oracle_best_rank_pct": (
                        float(rank.get("oracle_geodesic_best_rank_pct"))
                        if rank and pd.notna(rank.get("oracle_geodesic_best_rank_pct"))
                        else None
                    ),
                    "selected_geodesic": (
                        float(rank.get("selected_oracle_geodesic"))
                        if rank and pd.notna(rank.get("selected_oracle_geodesic"))
                        else None
                    ),
                    "eval_dir": str(eval_dir) if summary else "",
                }
            )
    return pd.DataFrame(rows)


def collect_split_rows(output_dir: Path, seeds: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for kind in ["true", "shuffled"]:
            path = output_dir / f"seed{seed}" / f"train_nooverlap_{kind}" / "pair_distance_head_summary.json"
            summary = read_json(path)
            if summary is None:
                rows.append({"seed": seed, "head": kind, "status": "missing"})
                continue
            diag = summary.get("sampling_diagnostics", {})
            rows.append(
                {
                    "seed": seed,
                    "head": kind,
                    "status": "ok",
                    "train_pairs": summary.get("train_pairs"),
                    "val_pairs": summary.get("val_pairs"),
                    "excluded_manifest_rows": diag.get("excluded_manifest_rows"),
                    "excluded_manifest_episodes": diag.get("excluded_manifest_episodes"),
                    "unique_pair_rows": diag.get("unique_pair_rows"),
                    "row_overlap": diag.get("unique_pair_rows_overlapping_manifest_rows"),
                    "episode_overlap": diag.get("unique_pair_rows_overlapping_manifest_episodes"),
                    "train_delta_mean": diag.get("train_temporal_delta_mean"),
                    "val_delta_mean": diag.get("val_temporal_delta_mean"),
                    "best_val_rmse": summary.get("best_val_rmse"),
                }
            )
    return pd.DataFrame(rows)


def aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    ok = rows[rows["status"].isin(["ok", "partial"])].copy()
    if ok.empty:
        return pd.DataFrame()
    metrics = [
        "success_rate",
        "spearman_geodesic",
        "oracle_best_rank_pct",
        "selected_geodesic",
        "closed_loop_final_distance",
    ]
    agg = ok.groupby(["label", "selector", "supervision"], sort=False)[metrics].agg(["mean", "std", "count"])
    agg.columns = ["_".join(col).strip("_") for col in agg.columns.to_flat_index()]
    return agg.reset_index()


def md_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows found._"
    slim = df.loc[:, [c for c in columns if c in df.columns]].copy()
    for col in slim.columns:
        if pd.api.types.is_numeric_dtype(slim[col]):
            slim[col] = slim[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.3f}")
    return slim.to_markdown(index=False)


def write_summary(args: argparse.Namespace, rows: pd.DataFrame, agg: pd.DataFrame, split: pd.DataFrame) -> None:
    lines = [
        "# TRM Hard n100 Episode-Held-Out Main Experiment",
        "",
        "## Command",
        "",
        "```bash",
        "bash scripts/analysis/run_trm_hard_n100_nooverlap_multiseed.sh",
        "```",
        "",
        "## Fixed Configuration",
        "",
        "```json",
        json.dumps(
            {
                "manifest": str(args.manifest),
                "seeds": args.seeds,
                "eval_budget": args.eval_budget,
                "solver_num_samples": args.solver_num_samples,
                "solver_n_steps": args.solver_n_steps,
                "solver_topk": args.solver_topk,
                "num_candidates": args.num_candidates,
                "output_dir": str(args.output_dir),
            },
            indent=2,
            sort_keys=True,
        ),
        "```",
        "",
        "This experiment trains new temporal TRM heads from logged trajectories after excluding every evaluation start/goal episode listed in the hard n100 manifest. The encoder, dynamics/world model, hard n100 manifest, planner, CEM budget, and SCSA candidate budget are fixed. The shuffled head uses the same state exposure and architecture with permuted labels.",
        "",
        "## Aggregate Table",
        "",
        md_table(
            agg,
            [
                "selector",
                "supervision",
                "success_rate_mean",
                "success_rate_std",
                "spearman_geodesic_mean",
                "oracle_best_rank_pct_mean",
                "selected_geodesic_mean",
                "closed_loop_final_distance_mean",
                "success_rate_count",
            ],
        ),
        "",
        "## Split / Leakage Proof",
        "",
        md_table(
            split,
            [
                "seed",
                "head",
                "status",
                "excluded_manifest_rows",
                "excluded_manifest_episodes",
                "unique_pair_rows",
                "row_overlap",
                "episode_overlap",
                "train_delta_mean",
                "val_delta_mean",
                "best_val_rmse",
            ],
        ),
        "",
        "Rows with row_overlap=0 and episode_overlap=0 prove that no training or validation temporal-pair endpoint came from the held-out evaluation rows or from any evaluation start/goal episode.",
        "",
        "## Per-Seed Rows",
        "",
        md_table(
            rows,
            [
                "seed",
                "selector",
                "status",
                "success_rate",
                "spearman_geodesic",
                "oracle_best_rank_pct",
                "selected_geodesic",
                "closed_loop_final_distance",
            ],
        ),
        "",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3072, 3073, 3074])
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--solver-num-samples", type=int, default=300)
    parser.add_argument("--solver-n-steps", type=int, default=10)
    parser.add_argument("--solver-topk", type=int, default=30)
    parser.add_argument("--num-candidates", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_rows(args.output_dir, args.seeds)
    agg = aggregate(rows)
    split = collect_split_rows(args.output_dir, args.seeds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "all_seed_rows.csv", index=False)
    agg.to_csv(args.output_dir / "aggregate_summary.csv", index=False)
    split.to_csv(args.output_dir / "split_leakage_proof.csv", index=False)
    write_summary(args, rows, agg, split)
    print(f"wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
