# Reproducibility Guide

## Environment

For the self-contained non-TwoRoom benchmark:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[analysis,dev]"
```

For TwoRoom paper-scale runs, additionally place external checkouts at:

```text
third_party/stable-worldmodel
third_party/le-wm
```

The TwoRoom scripts expect the same frozen world-model checkpoints and dataset cache used to build the evaluation manifest. They do not retrain the encoder, dynamics, or world model.

## Main Commands

Episode-held-out no-overlap audit:

```bash
bash scripts/analysis/run_trm_hard_n100_nooverlap_multiseed.sh
```

Hard n100 baseline table:

```bash
bash scripts/analysis/run_trm_hard_n100_baseline_multiseed.sh
```

Layout shift and doorway coverage decisive checks:

```bash
bash scripts/analysis/run_trm_decisive_reviews.sh
```

Non-TwoRoom visual navigation benchmark:

```bash
python scripts/analysis/run_visual_fourrooms_trm_benchmark.py \
  --output-dir outputs/trm_non_tworoom_alternating_rooms \
  --maze-kind alternating_rooms \
  --train-seeds 3072 3073 3074
```

## Important Variables

All TwoRoom scripts are configured through environment variables:

| Variable | Purpose |
| --- | --- |
| `CACHE_DIR` | Stable-WorldModel cache containing datasets and, when used, checkpoint roots |
| `STABLEWM_HOME` | Stable-WorldModel home/cache root |
| `POLICY_ROOT` | Directory containing frozen LeWM policy checkpoint directories |
| `POLICY_PREFIX` | Prefix used to resolve seed-specific policy directories |
| `POLICY` | Single frozen policy checkpoint directory for single-seed scripts |
| `MANIFEST` / `BASE_MANIFEST` | Fixed evaluation manifest |
| `OUT` | Output directory |
| `SEEDS` | Space-separated checkpoint seeds |
| `EXPECTED_ROWS` | Optional fail-fast HDF5 row-count check; set to `0` only for intentional dataset changes |

Example:

```bash
export CACHE_DIR="$PWD/.cache/stablewm"
export POLICY_ROOT="$PWD/.cache/stablewm_numproj_aligned_go25_b50_v1"
export MANIFEST="results/analysis/tworoom_cross_model_probe_control/manifests_fullcache/matched_hard_n100_seed44.csv"
export SEEDS="3072 3073 3074"
bash scripts/analysis/run_trm_hard_n100_nooverlap_multiseed.sh
```

## Fixed-Selector Protocol

The paper-scale comparisons keep the encoder, dynamics/world model, manifest, planner horizon, CEM samples, CEM iterations, top-k, candidate seed, and SCSA candidate count fixed within each checkpoint seed. Only the terminal selector changes.

## Expected Published Summaries

The lightweight tables under `results/published/` are copied from completed runs and are useful for sanity-checking a rerun:

- `hard_n100_episode_heldout`: raw `7.0 +/- 8.2%`, TRM `96.7 +/- 2.1%`, shuffled `0.0 +/- 0.0%`
- `hard_n100_baselines`: raw, standardized L2, linear, diagonal Mahalanobis, decoded XY, temporal TRM, pairwise MLP, ranking-loss, shuffled, and oracle rows
- `tworoom_layout_coverage`: wall/door-position variants and doorway-balanced recovery
- `non_tworoom_alternating_rooms`: self-contained pixel navigation benchmark
