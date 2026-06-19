# TRM Hard n100 Multi-Seed Baselines

## Command

```bash
bash scripts/analysis/run_trm_hard_n100_baseline_multiseed.sh
```

## Fixed Configuration

```json
{
  "eval_budget": 50,
  "manifest": "results/analysis/tworoom_cross_model_probe_control/manifests_fullcache/matched_hard_n100_seed44.csv",
  "num_candidates": 300,
  "output_dir": "results/analysis/trm_hard_n100_baseline_multiseed_20260608",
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

All rows keep the encoder, dynamics/world model, hard n100 manifest, planner, CEM budget, and SCSA candidate budget fixed within each checkpoint seed. Linear, Mahalanobis, pairwise MLP, ranking-loss, decoded-XY, and oracle rows are diagnostic metric baselines; the deployable TRM row is the temporal logged-pair head. Shuffled temporal labels preserve architecture and state exposure while destroying temporal structure.

## Aggregate Table

| selector               | supervision         |   success_rate_mean |   success_rate_std |   spearman_geodesic_mean |   oracle_best_rank_pct_mean |   selected_geodesic_mean |   closed_loop_final_distance_mean |   success_rate_count |
|:-----------------------|:--------------------|--------------------:|-------------------:|-------------------------:|----------------------------:|-------------------------:|----------------------------------:|---------------------:|
| Raw latent MSE         | none                |               7     |              8.185 |                    0.007 |                      38.949 |                  166.22  |                           139.719 |                    3 |
| Standardized L2        | latent stats        |               3.333 |              3.215 |                    0.007 |                      40.341 |                  166.452 |                           147.594 |                    3 |
| Linear abs-diff metric | geodesic diagnostic |              15.333 |             12.22  |                    0.354 |                      17.808 |                  145.844 |                            88.748 |                    3 |
| Diag. Mahalanobis      | geodesic diagnostic |              21.333 |             10.017 |                    0.279 |                      18.928 |                  150.091 |                            99.37  |                    3 |
| Decoded XY geodesic    | XY probe diagnostic |              93.333 |              2.082 |                    0.857 |                       0.561 |                  130.072 |                            10.905 |                    3 |
| Temporal TRM           | logged temporal     |              97     |              3.464 |                    0.678 |                       3.788 |                  137.593 |                             7.853 |                    3 |
| Pairwise MLP TRM       | geodesic diagnostic |              99.333 |              1.155 |                    0.908 |                       0.454 |                  130.089 |                             7.614 |                    3 |
| Ranking-loss TRM       | geodesic diagnostic |              95.667 |              5.132 |                    0.839 |                       0.705 |                  132.935 |                             9.22  |                    3 |
| Shuffled temporal      | shuffled temporal   |               0     |              0     |                    0.053 |                      44.098 |                  154.041 |                           138.861 |                    3 |
| Oracle geodesic        | oracle upper bound  |             100     |              0     |                    1     |                       0     |                  124.629 |                             5.739 |                    3 |

## Key Figure

![Hard n100 baseline success](hard_n100_baseline_success.png)

## Per-Seed Rows

|   seed | selector               | status   |   success_rate |   spearman_geodesic |   oracle_best_rank_pct |   selected_geodesic |   closed_loop_final_distance |
|-------:|:-----------------------|:---------|---------------:|--------------------:|-----------------------:|--------------------:|-----------------------------:|
|   3072 | Raw latent MSE         | ok       |             16 |               0.018 |                 31.709 |             168.806 |                      128.443 |
|   3072 | Standardized L2        | ok       |              7 |              -0.004 |                 34.836 |             169.426 |                      143.859 |
|   3072 | Linear abs-diff metric | ok       |             18 |               0.421 |                 16.017 |             140.977 |                       82.386 |
|   3072 | Diag. Mahalanobis      | ok       |             31 |               0.392 |                 13.438 |             143.941 |                       81.978 |
|   3072 | Decoded XY geodesic    | ok       |             95 |               0.878 |                  0.448 |             128.209 |                        9.05  |
|   3072 | Temporal TRM           | ok       |             99 |               0.729 |                  3.86  |             134.791 |                        8.224 |
|   3072 | Pairwise MLP TRM       | ok       |            100 |               0.918 |                  0.448 |             127.366 |                        8.111 |
|   3072 | Ranking-loss TRM       | ok       |             97 |               0.832 |                  0.669 |             131.113 |                        8.503 |
|   3072 | Shuffled temporal      | ok       |              0 |               0.119 |                 34.003 |             147.123 |                      123.764 |
|   3072 | Oracle geodesic        | ok       |            100 |               1     |                  0     |             124.629 |                        5.739 |
|   3073 | Raw latent MSE         | ok       |              5 |              -0.011 |                 37.87  |             164.334 |                      139.602 |
|   3073 | Standardized L2        | ok       |              2 |              -0.006 |                 39.983 |             164.486 |                      148.596 |
|   3073 | Linear abs-diff metric | ok       |             26 |               0.386 |                 14.987 |             145.07  |                       77.979 |
|   3073 | Diag. Mahalanobis      | ok       |             22 |               0.24  |                 18.746 |             149.998 |                       94.043 |
|   3073 | Decoded XY geodesic    | ok       |             91 |               0.884 |                  0.438 |             127.689 |                       12.144 |
|   3073 | Temporal TRM           | ok       |             99 |               0.626 |                  4.124 |             131.603 |                        7.066 |
|   3073 | Pairwise MLP TRM       | ok       |            100 |               0.922 |                  0.358 |             127.178 |                        7.175 |
|   3073 | Ranking-loss TRM       | ok       |            100 |               0.874 |                  0.425 |             128.283 |                        7.781 |
|   3073 | Shuffled temporal      | ok       |              0 |               0.101 |                 46.686 |             153.781 |                      137.177 |
|   3073 | Oracle geodesic        | ok       |            100 |               1     |                  0     |             124.629 |                        5.739 |
|   3074 | Raw latent MSE         | ok       |              0 |               0.013 |                 47.268 |             165.519 |                      151.111 |
|   3074 | Standardized L2        | ok       |              1 |               0.032 |                 46.204 |             165.444 |                      150.329 |
|   3074 | Linear abs-diff metric | ok       |              2 |               0.254 |                 22.421 |             151.484 |                      105.881 |
|   3074 | Diag. Mahalanobis      | ok       |             11 |               0.203 |                 24.599 |             156.334 |                      122.088 |
|   3074 | Decoded XY geodesic    | ok       |             94 |               0.809 |                  0.796 |             134.317 |                       11.52  |
|   3074 | Temporal TRM           | ok       |             93 |               0.679 |                  3.381 |             146.384 |                        8.269 |
|   3074 | Pairwise MLP TRM       | ok       |             98 |               0.884 |                  0.555 |             135.721 |                        7.555 |
|   3074 | Ranking-loss TRM       | ok       |             90 |               0.81  |                  1.02  |             139.41  |                       11.375 |
|   3074 | Shuffled temporal      | ok       |              0 |              -0.061 |                 51.605 |             161.22  |                      155.642 |
|   3074 | Oracle geodesic        | ok       |            100 |               1     |                  0     |             124.629 |                        5.739 |

## Leakage Control Note

The strong metric baselines are trained post hoc from the fixed offline cache and evaluated on the fixed hard n100 manifest. Temporal TRM uses logged same-episode temporal separation, not evaluation success, SCSA oracle costs, or closed-loop outcomes. Geodesic-supervised metric rows are explicitly diagnostic and should not be presented as the deployable temporal recipe.

## Failure Reasons

- Raw latent MSE and standardized L2 both fail because candidate ordering remains almost uncorrelated with oracle geodesic quality (Spearman 0.007) and the oracle-best candidate stays buried around rank percentiles 38.949 and 40.341.
- Linear abs-diff and diagonal Mahalanobis improve ranking but not enough to make closed-loop control reliable; success remains 15.333% and 21.333%.
- Shuffled temporal labels keep the same state exposure and architecture but reach 0.000% success, separating temporal structure from generic learned-scalar effects.
- Decoded XY, temporal TRM, and geodesic-supervised diagnostic heads show that the fixed candidate pools contain good plans when the terminal selector exposes the right reachability geometry.

## Next Steps

- Keep decoded-XY and geodesic-supervised rows framed as diagnostic baselines rather than deployable temporal TRM.
- If more space is available, report the standard deviations from this summary in the appendix table.
- A future stronger test would repeat the same multi-seed baseline matrix on one additional visual navigation domain.
