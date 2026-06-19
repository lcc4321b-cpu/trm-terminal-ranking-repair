# Data Split And Leakage Controls

TRM heads are post-hoc selectors trained from logged trajectory pairs. Evaluation uses a fixed candidate manifest and fixed planner budget.

## Episode-Held-Out TwoRoom

The hard n100 no-overlap audit trains temporal heads after excluding every evaluation start/goal row and every evaluation start/goal episode listed in the manifest.

Published proof:

```text
results/published/hard_n100_episode_heldout/split_leakage_proof.csv
```

The completed run reports:

- 200 evaluation start/goal rows excluded
- 193 source episodes excluded
- `row_overlap = 0`
- `episode_overlap = 0`

This rules out direct reuse of evaluation endpoints or their source episodes in temporal-pair training and validation.

## Same-Candidate Audits

SCSA ranking evaluates selector scores over the same candidate set for raw latent MSE, TRM, shuffled controls, and diagnostic baselines. Candidate generation, solver seed, CEM budget, and manifest are held fixed.

## Diagnostic Baselines

Decoded XY, geodesic-supervised pairwise MLP, ranking-loss TRM, and oracle geodesic rows are diagnostic. They use stronger information than deployable temporal TRM and should not be described as the deployable method.

## Coverage Stress

Coverage variants alter the logged pair/data coverage used to train the terminal metric while leaving the policy checkpoint, evaluation manifest, closed-loop budget, and SCSA candidate budget fixed. Doorway-balanced recovery is evidence that connectivity-critical coverage is necessary for the learned reachability geometry.

## Layout Variants

Held-out layout experiments re-render start/goal observations and rebuild oracle geometry under wall/door variants. They test bounded visual/layout shift, not zero-shot layout invariance.
