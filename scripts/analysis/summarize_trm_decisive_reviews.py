#!/usr/bin/env python3
"""Summarize decisive TwoRoom TRM layout and doorway coverage experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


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


def collect_layout(output_dir: Path) -> pd.DataFrame:
    rows = []
    for eval_dir in sorted(output_dir.glob("layout_*_eval")):
        summary = read_json(eval_dir / "summary_metrics.json")
        if summary is None:
            continue
        stem = eval_dir.name.removeprefix("layout_").removesuffix("_eval")
        layout = str(summary.get("layout_variant", ""))
        label = stem[: -(len(layout) + 1)] if stem.endswith(f"_{layout}") else stem
        rank = read_rank(output_dir / f"layout_{label}_{layout}_rank" / "candidate_ranking_summary.csv") or {}
        rows.append(
            {
                "layout_variant": layout,
                "metric": label,
                "success_rate": summary.get("success_rate"),
                "mean_final_distance": summary.get("mean_final_distance_to_target"),
                "spearman_geodesic": rank.get("selector_vs_oracle_geodesic_spearman"),
                "oracle_best_rank_pct": rank.get("oracle_geodesic_best_rank_pct"),
                "selected_geodesic": rank.get("selected_oracle_geodesic"),
                "num_eval": summary.get("num_eval"),
            }
        )
    return pd.DataFrame(rows)


def collect_coverage(output_dir: Path) -> pd.DataFrame:
    rows = []
    for eval_dir in sorted(output_dir.glob("eval_coverage_*")):
        summary = read_json(eval_dir / "summary_metrics.json")
        if summary is None:
            continue
        label = eval_dir.name.removeprefix("eval_coverage_")
        rank = read_rank(output_dir / f"rank_coverage_{label}" / "candidate_ranking_summary.csv") or {}
        rows.append(
            {
                "coverage": label,
                "success_rate": summary.get("success_rate"),
                "mean_final_distance": summary.get("mean_final_distance_to_target"),
                "spearman_geodesic": rank.get("selector_vs_oracle_geodesic_spearman"),
                "oracle_best_rank_pct": rank.get("oracle_geodesic_best_rank_pct"),
                "selected_geodesic": rank.get("selected_oracle_geodesic"),
                "num_eval": summary.get("num_eval"),
            }
        )
    order = {"doorway_rare": 0, "doorway_balanced": 1, "mixed": 2, "random": 3}
    df = pd.DataFrame(rows)
    if not df.empty:
        df["_order"] = df["coverage"].map(order).fillna(99)
        df = df.sort_values(["_order", "coverage"]).drop(columns=["_order"])
    return df


def collect_failures(output_dir: Path) -> pd.DataFrame:
    rows = []
    for per_path in sorted(output_dir.glob("**/per_episode.csv")):
        df = pd.read_csv(per_path)
        if "failure_type" not in df:
            continue
        label = per_path.parent.name
        counts = df["failure_type"].value_counts().to_dict()
        row = {"run": label, "num_eval": len(df)}
        row.update(counts)
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)


def plot_bars(df: pd.DataFrame, x: str, hue: str | None, y: str, title: str, path: Path) -> None:
    if df.empty or y not in df:
        return
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(df)), 4))
    if hue is None:
        ax.bar(df[x].astype(str), df[y].astype(float))
    else:
        pivot = df.pivot(index=x, columns=hue, values=y)
        pivot.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_ylabel(y)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def md_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_No completed rows found._"
    out = df[cols].copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    return out.to_markdown(index=False)


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    layout_df = collect_layout(output_dir)
    coverage_df = collect_coverage(output_dir)
    failures_df = collect_failures(output_dir)

    layout_csv = output_dir / "all_layout_variant_metrics.csv"
    coverage_csv = output_dir / "all_coverage_metrics.csv"
    failure_csv = output_dir / "all_failure_counts.csv"
    if not layout_df.empty:
        layout_df.to_csv(layout_csv, index=False)
    if not coverage_df.empty:
        coverage_df.to_csv(coverage_csv, index=False)
    if not failures_df.empty:
        failures_df.to_csv(failure_csv, index=False)

    layout_fig = output_dir / "layout_variant_success.png"
    coverage_fig = output_dir / "coverage_recovery.png"
    plot_bars(layout_df, "layout_variant", "metric", "success_rate", "Held-out layout closed-loop success", layout_fig)
    plot_bars(coverage_df, "coverage", None, "success_rate", "Doorway coverage recovery", coverage_fig)

    train_balanced = read_json(output_dir / "train_doorway_balanced" / "metric_baseline_summary.json") or {}
    manifest_diag = read_json(output_dir / "layout_manifests" / "layout_manifest_diagnostics.json") or {}

    lines = [
        "# TRM Decisive TwoRoom Reviews",
        "",
        "## Commands",
        "",
        "Primary entry point:",
        "",
        "```bash",
        "bash scripts/analysis/run_trm_decisive_reviews.sh",
        "```",
        "",
        f"Output directory: `{output_dir}`",
        f"Policy checkpoint: `{args.policy}`",
        f"Default hard manifest: `{args.manifest}`",
        f"Eval budget/CEM: budget={args.eval_budget}, samples={args.solver_num_samples}, steps={args.solver_n_steps}, topk={args.solver_topk}",
        f"Ranking candidates: {args.num_candidates}",
        "",
        "## Layout Variants",
        "",
        "The held-out layout evaluator re-renders start and goal images under the variant and creates the rollout env with the same wall/door init values. Oracle geometry is also rebuilt from that variant.",
        "",
    ]
    if manifest_diag:
        diag_rows = []
        for item in manifest_diag.get("variants", []):
            diag_rows.append(
                {
                    "layout_variant": item.get("layout_variant"),
                    "cross_wall": item.get("cross_wall"),
                    "same_room": item.get("same_room"),
                    "door_required": item.get("door_required"),
                    "mean_geodesic": item.get("mean_geodesic"),
                    "manifest": item.get("manifest"),
                }
            )
        lines.append(md_table(pd.DataFrame(diag_rows), ["layout_variant", "cross_wall", "same_room", "door_required", "mean_geodesic", "manifest"]))
        lines.append("")

    lines.extend(
        [
            "## Held-out Layout Results",
            "",
            md_table(
                layout_df,
                [
                    "layout_variant",
                    "metric",
                    "success_rate",
                    "spearman_geodesic",
                    "oracle_best_rank_pct",
                    "selected_geodesic",
                    "mean_final_distance",
                    "num_eval",
                ],
            ),
            "",
        ]
    )
    if layout_fig.exists():
        lines.extend(["![Held-out layout success](layout_variant_success.png)", ""])

    lines.extend(
        [
            "## Doorway Coverage Recovery",
            "",
            md_table(
                coverage_df,
                [
                    "coverage",
                    "success_rate",
                    "spearman_geodesic",
                    "oracle_best_rank_pct",
                    "selected_geodesic",
                    "mean_final_distance",
                    "num_eval",
                ],
            ),
            "",
        ]
    )
    if coverage_fig.exists():
        lines.extend(["![Coverage recovery](coverage_recovery.png)", ""])

    if train_balanced:
        lines.extend(
            [
                "## Doorway-balanced Training Check",
                "",
                md_table(
                    pd.DataFrame(
                        [
                            {
                                "coverage": train_balanced.get("coverage"),
                                "row_pool_size": train_balanced.get("row_pool_size"),
                                "train_cross_wall": train_balanced.get("train_pair_diagnostics", {}).get("cross_wall"),
                                "train_near_door_endpoint": train_balanced.get("train_pair_diagnostics", {}).get("near_door_endpoint"),
                                "val_spearman": train_balanced.get("pair_head_val_spearman"),
                                "val_rmse": train_balanced.get("pair_head_val_rmse"),
                            }
                        ]
                    ),
                    ["coverage", "row_pool_size", "train_cross_wall", "train_near_door_endpoint", "val_spearman", "val_rmse"],
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Failure Reasons",
            "",
            md_table(failures_df, list(failures_df.columns)[:10]) if not failures_df.empty else "_No per-episode files found._",
            "",
            "## Interpretation",
            "",
            "- Layout shift is decisive only if TRM/hybrid keep both ranking Spearman and closed-loop success above raw latent on wall/door variants.",
            "- Coverage recovery is decisive only if doorway-balanced moves the previous doorway-rare failure toward mixed/random on both Spearman and closed-loop success.",
            "- Encoder, dynamics, policy checkpoint, planner horizon, CEM samples, and candidate budget are fixed; only post-hoc terminal metrics and logged coverage change.",
            "",
            "## Next Steps",
            "",
            "- If layout success drops while Spearman remains high, inspect visual encoder sensitivity to unseen wall orientation and consider lightweight layout augmentation for metric training.",
            "- If doorway-balanced improves Spearman but not success, inspect CEM selected trajectories near the door for action-distribution mismatch.",
            "- If both recover, this supports the mechanism claim that TRM is learning reachability geometry when connectivity-critical coverage is present.",
            "",
        ]
    )

    with (output_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {output_dir / 'summary.md'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--eval-budget", type=int, default=50)
    parser.add_argument("--solver-num-samples", type=int, default=300)
    parser.add_argument("--solver-n-steps", type=int, default=10)
    parser.add_argument("--solver-topk", type=int, default=30)
    parser.add_argument("--num-candidates", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
