# Terminal Ranking Metric Repair

This repository contains the public reproduction code for the TRM diagnostic experiments on fixed latent world-model planners.

TRM is a minimal, post-hoc terminal selector repair: train a horizon-matched pairwise score from logged trajectories, then use it only when ranking candidate terminal latents. The encoder, dynamics/world model, candidate manifest, planner, and CEM budget stay fixed.

## What This Supports

The defensible claim is narrow:

> Fixed latent planners can fail because raw terminal latent MSE ranks viable candidate plans poorly. A temporal pairwise score trained from logged trajectory coverage can repair candidate selection when the pool already contains feasible plans and the logged data covers connectivity-critical regions.

This is not a zero-shot layout-invariant metric, not a replacement for world-model training, and not a fix for contact/dynamics failures.

## Repository Layout

```text
scripts/analysis/                  Exact experiment and summary entry points
src/trm_repair/                    Small reusable pairwise-head utilities
results/published/                 Lightweight result tables and figures
docs/                              Reproduction, split, privacy, and scope notes
examples/                          Small local smoke entry points
tests/                             CPU smoke tests for the reusable pieces
```

Large datasets, checkpoints, videos, logs, private server paths, and vendored upstream repositories are intentionally excluded.

## Quick CPU Smoke

The non-TwoRoom visual navigation benchmark is self-contained and does not require Stable-WorldModel or LeWM checkpoints:

```bash
python -m pip install -e ".[analysis,dev]"
pytest -q
python scripts/analysis/run_visual_fourrooms_trm_benchmark.py \
  --output-dir outputs/smoke_non_tworoom \
  --maze-kind alternating_rooms \
  --grid-size 15 \
  --train-seeds 11 \
  --eval-episodes 6 \
  --train-trajectories 80 \
  --train-pairs 512 \
  --val-pairs 128 \
  --epochs 1 \
  --batch-size 128 \
  --horizon 8 \
  --max-steps 35 \
  --num-samples 32 \
  --cem-iters 2 \
  --topk 8 \
  --route-candidates 4 \
  --scsa-candidates 32 \
  --device cpu
```

Convenience wrappers are also provided as `examples/run_non_tworoom_smoke.sh` and `examples/run_non_tworoom_smoke.ps1`.

For a fuller non-TwoRoom run:

```bash
python scripts/analysis/run_visual_fourrooms_trm_benchmark.py \
  --output-dir outputs/trm_non_tworoom_alternating_rooms \
  --maze-kind alternating_rooms \
  --train-seeds 3072 3073 3074
```

## Paper-Scale TwoRoom Runs

TwoRoom experiments require the same external assets used by the paper:

- Stable-WorldModel checkout at `third_party/stable-worldmodel`
- LeWM checkout at `third_party/le-wm`
- a Stable-WorldModel cache containing the TwoRoom HDF5 dataset
- frozen LeWM policy checkpoints
- the hard n100 candidate manifest

Main entry points:

```bash
bash scripts/analysis/run_trm_hard_n100_nooverlap_multiseed.sh
bash scripts/analysis/run_trm_hard_n100_baseline_multiseed.sh
bash scripts/analysis/run_trm_decisive_reviews.sh
```

The scripts expose paths through environment variables such as `CACHE_DIR`, `POLICY_ROOT`, `POLICY_PREFIX`, `MANIFEST`, `OUT`, and `SEEDS`; see [docs/reproducibility.md](docs/reproducibility.md).

## Published Result Summaries

- [hard n100 baselines](results/published/hard_n100_baselines/summary.md)
- [episode-held-out no-overlap audit](results/published/hard_n100_episode_heldout/summary.md)
- [TwoRoom layout and coverage decisive reviews](results/published/tworoom_layout_coverage/summary.md)
- [non-TwoRoom visual navigation benchmark](results/published/non_tworoom_alternating_rooms/summary.md)

## Privacy And Release Hygiene

The public package was curated from a larger research workspace. It excludes generated caches, model weights, raw datasets, private hostnames/IPs, local absolute paths, shell histories, environment snapshots, and credentials. The release policy is documented in [docs/privacy_review.md](docs/privacy_review.md).

## License

MIT. External dependencies keep their own licenses.
