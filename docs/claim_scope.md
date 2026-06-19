# Claim Scope

TRM is best read as a diagnostic intervention, not as a broad world-model replacement.

## Positive Claim

When a fixed latent planner already samples viable candidate plans, raw latent terminal MSE can still fail by ranking those candidates poorly. A horizon-matched temporal pairwise score trained from logged trajectories can repair this planner-facing bottleneck if logged coverage includes connectivity-critical regions.

## Evidence Included Here

- hard n100 TwoRoom no-overlap audit with evaluation episodes excluded from TRM training
- multi-seed baseline table under the same checkpoint/manifest/planner budget
- same-candidate SCSA ranking audits
- wall/door-position layout variants
- doorway-rare versus doorway-balanced coverage recovery
- non-TwoRoom visual navigation benchmark with raw, TRM, shuffled, and oracle selectors

## Non-Claims

TRM is not:

- a zero-shot layout-invariant metric
- a replacement for encoder or dynamics training
- a guarantee that candidate pools contain feasible plans
- a repair for contact-heavy dynamics or execution failures
- a claim that all latent world models share the same failure mode

PushT-style contact-heavy tasks should be interpreted as boundary cases separating ranking repair from full control repair.
