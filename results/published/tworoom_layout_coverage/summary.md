# TRM Decisive TwoRoom Reviews

## Commands

Primary entry point:

```bash
bash scripts/analysis/run_trm_decisive_reviews.sh
```

Output directory: `results/analysis/trm_decisive_reviews_20260607`
Policy checkpoint: `.cache/stablewm_numproj_aligned_go25_b50_v1/tworoom_aligned_e10_h1_go25_b50_nsteps10_lewm_dim192_lambda0p1_numproj512_seed3072`
Default hard manifest: `results/analysis/tworoom_cross_model_probe_control/manifests_fullcache/matched_hard_n100_seed44.csv`
Eval budget/CEM: budget=50, samples=300, steps=10, topk=30
Ranking candidates: 300

## Layout Variants

The held-out layout evaluator re-renders start and goal images under the variant and creates the rollout env with the same wall/door init values. Oracle geometry is also rebuilt from that variant.

| layout_variant    |   cross_wall |   same_room |   door_required |   mean_geodesic | manifest                                                                                           |
|:------------------|-------------:|------------:|----------------:|----------------:|:---------------------------------------------------------------------------------------------------|
| vertical_door88   |           50 |          50 |              38 |         142.005 | results/analysis/trm_decisive_reviews_20260607/layout_manifests/vertical_door88_n100_seed607.csv   |
| vertical_door150  |           50 |          50 |              42 |         147.751 | results/analysis/trm_decisive_reviews_20260607/layout_manifests/vertical_door150_n100_seed607.csv  |
| horizontal_door88 |           50 |          50 |              38 |         144.964 | results/analysis/trm_decisive_reviews_20260607/layout_manifests/horizontal_door88_n100_seed607.csv |

## Held-out Layout Results

| layout_variant    | metric              |   success_rate |   spearman_geodesic |   oracle_best_rank_pct |   selected_geodesic |   mean_final_distance |   num_eval |
|:------------------|:--------------------|---------------:|--------------------:|-----------------------:|--------------------:|----------------------:|-----------:|
| horizontal_door88 | hybrid_pairwise_mlp |              0 |               0.108 |                 60.9   |             143.292 |               123.037 |        100 |
| vertical_door150  | hybrid_pairwise_mlp |             20 |               0.317 |                 30.95  |             137.133 |                73.07  |        100 |
| vertical_door88   | hybrid_pairwise_mlp |             20 |               0.571 |                 13.809 |             119.255 |                79.597 |        100 |
| horizontal_door88 | pairwise_mlp_trm    |              0 |               0.124 |                 70.324 |             141.655 |               126.638 |        100 |
| vertical_door150  | pairwise_mlp_trm    |             44 |               0.461 |                 27.107 |             129.471 |                41.111 |        100 |
| vertical_door88   | pairwise_mlp_trm    |             70 |               0.777 |                 10.107 |             109.974 |                26.079 |        100 |
| horizontal_door88 | raw_latent          |              0 |               0.052 |                 47.96  |             142.342 |               124.525 |        100 |
| vertical_door150  | raw_latent          |              4 |               0.016 |                 51.284 |             149.788 |               109.938 |        100 |
| vertical_door88   | raw_latent          |              7 |               0.13  |                 40.458 |             139.16  |               128.042 |        100 |

![Held-out layout success](layout_variant_success.png)

## Doorway Coverage Recovery

| coverage         |   success_rate |   spearman_geodesic |   oracle_best_rank_pct |   selected_geodesic |   mean_final_distance |   num_eval |
|:-----------------|---------------:|--------------------:|-----------------------:|--------------------:|----------------------:|-----------:|
| doorway_rare     |              0 |               0.795 |                 34.615 |             145.842 |               124.364 |        100 |
| doorway_balanced |            100 |               0.903 |                  0.488 |             128.393 |                 9.612 |        100 |
| mixed            |            100 |               0.905 |                  0.435 |             128.11  |                 8.292 |        100 |
| random           |            100 |               0.918 |                  0.448 |             127.366 |                 8.111 |        100 |

![Coverage recovery](coverage_recovery.png)

## Doorway-balanced Training Check

| coverage         |   row_pool_size |   train_cross_wall |   train_near_door_endpoint |   val_spearman |   val_rmse |
|:-----------------|----------------:|-------------------:|---------------------------:|---------------:|-----------:|
| doorway-balanced |           25000 |              25000 |                      25000 |          0.999 |      2.594 |

## Failure Reasons

| run                                               |   num_eval |   success |   same_room_not_precise |   wrong_room |   stuck_at_wall |   crossed_door_not_precise |
|:--------------------------------------------------|-----------:|----------:|------------------------:|-------------:|----------------:|---------------------------:|
| eval_coverage_doorway_balanced                    |        100 |       100 |                       0 |            0 |               0 |                          0 |
| eval_coverage_doorway_rare                        |        100 |         0 |                      49 |           47 |               4 |                          0 |
| eval_coverage_mixed                               |        100 |       100 |                       0 |            0 |               0 |                          0 |
| eval_coverage_random                              |        100 |       100 |                       0 |            0 |               0 |                          0 |
| layout_hybrid_pairwise_mlp_horizontal_door88_eval |        100 |         0 |                      46 |           49 |               5 |                          0 |
| layout_hybrid_pairwise_mlp_vertical_door150_eval  |        100 |        20 |                       5 |            8 |              67 |                          0 |
| layout_hybrid_pairwise_mlp_vertical_door88_eval   |        100 |        20 |                       4 |           11 |              62 |                          3 |
| layout_pairwise_mlp_trm_horizontal_door88_eval    |        100 |         0 |                      47 |           51 |               2 |                          0 |
| layout_pairwise_mlp_trm_vertical_door150_eval     |        100 |        44 |                       1 |           11 |              44 |                          0 |
| layout_pairwise_mlp_trm_vertical_door88_eval      |        100 |        70 |                       3 |            4 |              11 |                         12 |
| layout_raw_latent_horizontal_door88_eval          |        100 |         0 |                      46 |           48 |               6 |                          0 |
| layout_raw_latent_vertical_door150_eval           |        100 |         4 |                      10 |           12 |              74 |                          0 |
| layout_raw_latent_vertical_door88_eval            |        100 |         7 |                       9 |           17 |              67 |                          0 |

## Interpretation

- Layout shift is decisive only if TRM/hybrid keep both ranking Spearman and closed-loop success above raw latent on wall/door variants.
- Coverage recovery is decisive only if doorway-balanced moves the previous doorway-rare failure toward mixed/random on both Spearman and closed-loop success.
- Encoder, dynamics, policy checkpoint, planner horizon, CEM samples, and candidate budget are fixed; only post-hoc terminal metrics and logged coverage change.

## Next Steps

- If layout success drops while Spearman remains high, inspect visual encoder sensitivity to unseen wall orientation and consider lightweight layout augmentation for metric training.
- If doorway-balanced improves Spearman but not success, inspect CEM selected trajectories near the door for action-distribution mismatch.
- If both recover, this supports the mechanism claim that TRM is learning reachability geometry when connectivity-critical coverage is present.
