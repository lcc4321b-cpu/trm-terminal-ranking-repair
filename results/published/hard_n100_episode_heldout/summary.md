# TRM Hard n100 Episode-Held-Out Main Experiment

## Command

```bash
bash scripts/analysis/run_trm_hard_n100_nooverlap_multiseed.sh
```

## Fixed Configuration

```json
{
  "eval_budget": 50,
  "manifest": "results/analysis/tworoom_cross_model_probe_control/manifests_fullcache/matched_hard_n100_seed44.csv",
  "num_candidates": 300,
  "output_dir": "results/analysis/trm_hard_n100_nooverlap_multiseed_20260611",
  "seeds": [
    3072,
    3073,
    3074
  ],
  "solver_n_steps": 10,
  "solver_num_samples": 300,
  "solver_topk": 30
}
```

This experiment trains new temporal TRM heads from logged trajectories after excluding every evaluation start/goal episode listed in the hard n100 manifest. The encoder, dynamics/world model, hard n100 manifest, planner, CEM budget, and SCSA candidate budget are fixed. The shuffled head uses the same state exposure and architecture with permuted labels.

## Aggregate Table

| selector                      | supervision                               |   success_rate_mean |   success_rate_std |   spearman_geodesic_mean |   oracle_best_rank_pct_mean |   selected_geodesic_mean |   closed_loop_final_distance_mean |   success_rate_count |
|:------------------------------|:------------------------------------------|--------------------:|-------------------:|-------------------------:|----------------------------:|-------------------------:|----------------------------------:|---------------------:|
| Raw latent MSE                | none                                      |               7     |              8.185 |                    0.007 |                      38.949 |                  166.22  |                           139.719 |                    3 |
| Episode-held-out temporal TRM | logged temporal, eval episodes excluded   |              96.667 |              2.082 |                    0.577 |                       5.534 |                  138.592 |                            10.677 |                    3 |
| Episode-held-out shuffled     | shuffled temporal, eval episodes excluded |               0     |              0     |                    0.003 |                      56.627 |                  162.049 |                           150.547 |                    3 |

## Split / Leakage Proof

|   seed | head     | status   |   excluded_manifest_rows |   excluded_manifest_episodes |   unique_pair_rows |   row_overlap |   episode_overlap |   train_delta_mean |   val_delta_mean |   best_val_rmse |
|-------:|:---------|:---------|-------------------------:|-----------------------------:|-------------------:|--------------:|------------------:|-------------------:|-----------------:|----------------:|
|   3072 | true     | ok       |                      200 |                          193 |             164783 |             0 |                 0 |             31.447 |           31.33  |          13.495 |
|   3072 | shuffled | ok       |                      200 |                          193 |             164783 |             0 |                 0 |             31.447 |           31.33  |          26.47  |
|   3073 | true     | ok       |                      200 |                          193 |             164895 |             0 |                 0 |             31.508 |           31.577 |          13.43  |
|   3073 | shuffled | ok       |                      200 |                          193 |             164895 |             0 |                 0 |             31.508 |           31.577 |          26.515 |
|   3074 | true     | ok       |                      200 |                          193 |             164675 |             0 |                 0 |             31.552 |           31.601 |          13.378 |
|   3074 | shuffled | ok       |                      200 |                          193 |             164675 |             0 |                 0 |             31.552 |           31.601 |          26.236 |

Rows with row_overlap=0 and episode_overlap=0 prove that no training or validation temporal-pair endpoint came from the held-out evaluation rows or from any evaluation start/goal episode.

## Per-Seed Rows

|   seed | selector                      | status   |   success_rate |   spearman_geodesic |   oracle_best_rank_pct |   selected_geodesic |   closed_loop_final_distance |
|-------:|:------------------------------|:---------|---------------:|--------------------:|-----------------------:|--------------------:|-----------------------------:|
|   3072 | Raw latent MSE                | ok       |             16 |               0.018 |                 31.709 |             168.806 |                      128.443 |
|   3072 | Episode-held-out temporal TRM | ok       |             99 |               0.587 |                  7.856 |             136.124 |                        8.421 |
|   3072 | Episode-held-out shuffled     | ok       |              0 |               0.093 |                 59.308 |             162.225 |                      151.794 |
|   3073 | Raw latent MSE                | ok       |              5 |              -0.011 |                 37.87  |             164.334 |                      139.602 |
|   3073 | Episode-held-out temporal TRM | ok       |             96 |               0.558 |                  4.746 |             136.655 |                       12.899 |
|   3073 | Episode-held-out shuffled     | ok       |              0 |              -0.136 |                 58.308 |             166.305 |                      156.622 |
|   3074 | Raw latent MSE                | ok       |              0 |               0.013 |                 47.268 |             165.519 |                      151.111 |
|   3074 | Episode-held-out temporal TRM | ok       |             95 |               0.587 |                  4     |             142.998 |                       10.711 |
|   3074 | Episode-held-out shuffled     | ok       |              0 |               0.053 |                 52.264 |             157.617 |                      143.223 |

