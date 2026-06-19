#!/usr/bin/env python3
"""Summarize hard-n100 multi-seed TRM baseline rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


LABELS = [
    ("raw_latent", "Raw latent MSE", "none"),
    ("standardized_l2", "Standardized L2", "latent stats"),
    ("linear_metric", "Linear abs-diff metric", "geodesic diagnostic"),
    ("mahalanobis_metric", "Diag. Mahalanobis", "geodesic diagnostic"),
    ("decoded_xy", "Decoded XY geodesic", "XY probe diagnostic"),
    ("temporal_trm", "Temporal TRM", "logged temporal"),
    ("pairwise_mlp_trm", "Pairwise MLP TRM", "geodesic diagnostic"),
    ("ranking_loss_trm", "Ranking-loss TRM", "geodesic diagnostic"),
    ("shuffled", "Shuffled temporal", "shuffled temporal"),
    ("oracle_geodesic", "Oracle geodesic", "oracle upper bound"),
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


def fallback_eval(seed: int, label: str) -> Path | None:
    base = Path("results/analysis")
    extra = base / "trm_extra_reviews_20260606"
    extra_labels = {
        "raw_latent",
        "standardized_l2",
        "linear_metric",
        "mahalanobis_metric",
        "pairwise_mlp_trm",
        "ranking_loss_trm",
    }
    if seed == 3072 and label in extra_labels:
        return extra / f"eval_{label}"

    hard = base / "tworoom_cross_model_probe_control/mechanism_fullcache/hard_n100_eval"
    if label == "temporal_trm":
        return hard / f"lewm{seed}_balanced_temporal_pair_head"
    if label == "raw_latent":
        return hard / f"lewm{seed}_latent"

    if label == "shuffled":
        if seed == 3072:
            return base / "tworoom_cross_model_probe_control/mechanism_fullcache/temporal_shuffle_control/lewm3072_shuffle_temporal_hard_n100"
        return (
            base
            / "tworoom_cross_model_probe_control/mechanism_fullcache/temporal_shuffle_control_multiseed_v2/lewm_multiseed"
            / f"lewm{seed}_shuffle_temporal_hard_n100"
        )
    return None


def fallback_rank(seed: int, label: str) -> dict[str, Any] | None:
    extra = Path("results/analysis/trm_extra_reviews_20260606")
    if seed == 3072 and label in {
        "raw_latent",
        "standardized_l2",
        "linear_metric",
        "mahalanobis_metric",
        "pairwise_mlp_trm",
        "ranking_loss_trm",
    }:
        return read_rank(extra / f"rank_{label}" / "candidate_ranking_summary.csv")

    if seed != 3072:
        return None
    path = Path(
        "results/analysis/tworoom_cross_model_probe_control/mechanism_fullcache/"
        "temporal_candidate_alignment/lewm3072_hard_n100_true_vs_shuffle/"
        "candidate_cost_alignment_summary.csv"
    )
    if not path.exists():
        return None
    row = pd.read_csv(path).iloc[0].to_dict()
    prefixes = {
        "raw_latent": "latent",
        "decoded_xy": "decoded",
        "temporal_trm": "pair_head",
        "shuffled": "shuffled_pair_head",
    }
    prefix = prefixes.get(label)
    if prefix is None:
        return None
    return {
        "selector_vs_oracle_geodesic_spearman": row.get(f"{prefix}_vs_oracle_geodesic_spearman"),
        "selector_vs_oracle_euclidean_spearman": row.get(f"{prefix}_vs_oracle_euclidean_spearman"),
        "oracle_geodesic_best_rank_pct": row.get(f"oracle_geodesic_best_rank_pct_under_{prefix}"),
        "oracle_euclidean_best_rank_pct": row.get(f"oracle_euclidean_best_rank_pct_under_{prefix}"),
        "selected_oracle_geodesic": row.get(f"{prefix}_best_oracle_geodesic"),
        "selected_oracle_euclidean": row.get(f"{prefix}_best_oracle_euclidean"),
        "oracle_best_geodesic": row.get("oracle_best_oracle_geodesic"),
        "oracle_best_euclidean": row.get("oracle_best_oracle_euclidean"),
    }


def eval_dir_for(output_dir: Path, seed: int, label: str) -> Path | None:
    local = output_dir / f"seed{seed}" / f"eval_{label}"
    if (local / "summary_metrics.json").exists():
        return local
    fallback = fallback_eval(seed, label)
    if fallback is not None and (fallback / "summary_metrics.json").exists():
        return fallback
    return None


def rank_for(output_dir: Path, seed: int, label: str) -> dict[str, Any] | None:
    local = read_rank(output_dir / f"seed{seed}" / f"rank_{label}" / "candidate_ranking_summary.csv")
    if local is not None:
        return local
    return fallback_rank(seed, label)


def collect_rows(output_dir: Path, seeds: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        raw_rank = rank_for(output_dir, seed, "raw_latent")
        for label, display, supervision in LABELS:
            e_dir = eval_dir_for(output_dir, seed, label)
            summary = read_json(e_dir / "summary_metrics.json") if e_dir is not None else None
            rank = rank_for(output_dir, seed, label)
            if label == "oracle_geodesic":
                rank = rank or {}
                rank = {
                    **rank,
                    "selector_vs_oracle_geodesic_spearman": 1.0,
                    "selector_vs_oracle_euclidean_spearman": rank.get("selector_vs_oracle_euclidean_spearman"),
                    "oracle_geodesic_best_rank_pct": 0.0,
                    "selected_oracle_geodesic": (
                        raw_rank.get("oracle_best_geodesic")
                        if raw_rank is not None and pd.notna(raw_rank.get("oracle_best_geodesic"))
                        else None
                    ),
                    "oracle_best_geodesic": (
                        raw_rank.get("oracle_best_geodesic")
                        if raw_rank is not None and pd.notna(raw_rank.get("oracle_best_geodesic"))
                        else None
                    ),
                }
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
            eval_dir = e_dir or Path("")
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
                    "oracle_best_geodesic": (
                        float(rank.get("oracle_best_geodesic"))
                        if rank and pd.notna(rank.get("oracle_best_geodesic"))
                        else None
                    ),
                    "eval_dir": str(eval_dir) if summary else "",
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
    grouped = ok.groupby(["label", "selector", "supervision"], sort=False)
    agg = grouped[metrics].agg(["mean", "std", "count"])
    agg.columns = ["_".join(col).strip("_") for col in agg.columns.to_flat_index()]
    agg = agg.reset_index()
    order = {label: i for i, (label, _, _) in enumerate(LABELS)}
    agg["_order"] = agg["label"].map(order)
    return agg.sort_values("_order").drop(columns=["_order"])


def md_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows found._"
    slim = df.loc[:, [c for c in columns if c in df.columns]].copy()
    for col in slim.columns:
        if pd.api.types.is_numeric_dtype(slim[col]):
            slim[col] = slim[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.3f}")
    return slim.to_markdown(index=False)


def plot_summary(agg: pd.DataFrame, output_dir: Path) -> Path | None:
    if agg.empty or "success_rate_mean" not in agg:
        return None
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    labels = agg["selector"].astype(str).tolist()
    values = agg["success_rate_mean"].astype(float).tolist()
    ax.bar(labels, values, color="#506b8f")
    ax.set_ylabel("closed-loop success (%)")
    ax.set_xlabel("")
    ax.set_title("Hard n100 baseline success")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "hard_n100_baseline_success.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def write_summary(args: argparse.Namespace, rows: pd.DataFrame, agg: pd.DataFrame) -> None:
    fig = plot_summary(agg, args.output_dir)
    missing = rows[rows["status"] == "missing"].copy()
    lines = [
        "# TRM Hard n100 Multi-Seed Baselines",
        "",
        "## Command",
        "",
        "```bash",
        "bash scripts/analysis/run_trm_hard_n100_baseline_multiseed.sh",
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
        "All rows keep the encoder, dynamics/world model, hard n100 manifest, planner, CEM budget, and SCSA candidate budget fixed within each checkpoint seed. Linear, Mahalanobis, pairwise MLP, ranking-loss, decoded-XY, and oracle rows are diagnostic metric baselines; the deployable TRM row is the temporal logged-pair head. Shuffled temporal labels preserve architecture and state exposure while destroying temporal structure.",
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
    ]
    if fig is not None:
        lines.extend([f"![Hard n100 baseline success]({fig.name})", ""])
    lines.extend(
        [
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
            "## Leakage Control Note",
            "",
            "The strong metric baselines are trained post hoc from the fixed offline cache and evaluated on the fixed hard n100 manifest. Temporal TRM uses logged same-episode temporal separation, not evaluation success, SCSA oracle costs, or closed-loop outcomes. Geodesic-supervised metric rows are explicitly diagnostic and should not be presented as the deployable temporal recipe.",
            "",
        ]
    )
    if not missing.empty:
        lines.extend(
            [
                "## Missing Rows",
                "",
                md_table(missing, ["seed", "selector", "status"]),
                "",
            ]
        )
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "all_seed_rows.csv", index=False)
    agg.to_csv(args.output_dir / "aggregate_summary.csv", index=False)
    write_summary(args, rows, agg)
    print(f"wrote {args.output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
