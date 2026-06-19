# Visual AlternatingRooms TRM Benchmark

This is a non-TwoRoom, pixel-rendered navigation diagnostic. The encoder and dynamics are frozen; closed-loop CEM budget and SCSA candidate pools are fixed. Only the terminal selector changes.

## Aggregate Results

| selector | success_rate | success_std | spearman_geodesic | oracle_best_rank_pct | selected_geodesic | final_geodesic | num_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw | 3.333 | 0.000 | 0.520 | 37.874 | 40.533 | 36.633 | 1 |
| trm | 13.333 | 0.000 | 0.613 | 25.643 | 37.733 | 34.067 | 1 |
| shuffled | 0.000 | 0.000 | 0.189 | 46.535 | 45.133 | 48.100 | 1 |
| oracle | 60.000 | 0.000 | 1.000 | 0.000 | 34.467 | 1.433 | 1 |

## Controls

- Train seeds: 11
- Evaluation episodes: 30
- CEM budget: samples=128, iterations=4, topk=16, horizon=12, max_steps=90
- SCSA candidates per episode: 128
- Raw, TRM, shuffled, and oracle use the same manifest and planner budget. SCSA uses the same initial candidate pools within each train seed.

## Interpretation

If TRM improves both closed-loop success and SCSA ranking while shuffled labels do not, the terminal metric bottleneck appears outside TwoRoom as well. Oracle is an upper bound for candidate selection under exact graph distance.