# Encoder composition experiment results

All 27 prescribed runs completed. No condition demonstrates the required
reusable compound representations: transfer, ordinary prediction, and blocked
transfer gradients each have zero passing runs out of nine. The reuse loss
does update the visual encoder; the learned exposed codes nevertheless lose
primitive distinctions and fail the direct composition tests.

This is the approved structured visual-algebra experiment: full images, pixel-derived parsing, hard seven-state ports, and learned shared operation tables. No part values, true trees, or target labels enter training.

| Training | Passing runs | Source root | Unseen compounds 3–5 leaves | Compounds 6–8 leaves | Root outcome 8 leaves | Minimum correct body rows | Donor parent | Donor propagated root |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Transfer loss | 0/9 | 24.3% | 19.5% | 19.0% | 17.7% | 8/49 | 14.5% | 14.1% |
| Ordinary root prediction | 0/9 | 24.3% | 19.2% | 18.9% | 17.8% | 8/49 | 14.7% | 14.6% |
| Transfer gradient blocked to visual reader | 0/9 | 24.5% | 19.5% | 19.0% | 17.7% | 8/49 | 14.5% | 14.1% |

Values are medians across nine runs (three renderers × three initializations), with larger-size scores summarized across six, seven, and eight leaves. Full per-stratum counts, all gates, donor cases, and every run are saved; medians do not replace the individual pass criteria.

The transfer condition does not meet the prespecified robust structural criterion; this condition does not establish learned reusable compound representations.
The prespecified evidence rule for an incremental benefit from the transfer objective is not met.

Lower prediction accuracy than a control is permitted by this protocol, but it cannot replace correct compound-state semantics, unseen nesting, frozen state transfer, and operation necessity. If source outcome fitting is poor, the result diagnoses a failure to learn the source algebra at this budget rather than an isolated failure of transfer.

Active reuse-only visual updates were observed in 9/9 transfer runs at the audited training checkpoints. The blocked probes must have no visual gradients or updates. Detailed layer gradients and fresh-Adam parameter changes are in each run’s `reuse_gradient_audit.json`.

All runs use 1,000 warmup updates, 3,000 main updates, and 250 final all-source updates. Weights and parser are frozen for target grading. Temporary rule fitting uses source layouts only. Ordinary prediction has the same image/outcome batches and outer update counts; the transfer methods incur additional inner optimization, so this is not compute-matched superiority.

The grammar, two-body budget, finite-state cardinality, local perception, and value-erasing renderer are supplied priors. The result concerns this controlled visual algebra and does not establish arbitrary wiring discovery or a general JEPA objective.

[Machine-readable summary](../../../results/encoder_composition_20261103/summary.json) · [Campaign manifest](../../../results/encoder_composition_20261103/manifest.json) · [Independent implementation audit](ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.md) · [Approved proposal](ENCODER_COMPOSITION_PROPOSAL.md)

## Independent verification

The separate implementation auditor accepted the code after 19 tests, including
reuse-only Adam updates in every visual parameter block and a support-only test
of the higher-order gradient path. All 21 full-corpus reference checks produced
the expected positive or negative verdict before the learned campaign.

The [independent postrun audit](postrun_audit.md) then verified every run's
checkpoints, calibration, semantic counts and gates, operation tables,
necessity calculations, paired summaries, and frozen outputs. It replayed
8,718,516 internal body transitions using 10,644,750 archived leaf IDs, and all
677,376 donor cases. Separately, it freshly re-encoded 1,620 whole images.
The archived leaf IDs were inputs to the complete transition replay; they
were not all independently re-computed by the CNN.

All 27 runs fail each of the semantic, operation-table, donor-transfer, and
necessity test families. These are not failures solely of code naming or the
required frequency of successful runs. The best single learned body matches
21 of 49 semantic input pairs; the criterion requires at least 47 for each body.

## Posthoc source-only diagnosis

The following [diagnostics](posthoc_source_diagnostics.md) interpret the frozen
models. They do not change the primary mapping, thresholds, checkpoints, or
training procedure.

Every condition uses a median of four distinct primitive codes for seven
different primitive values. Even the best source-only relabeling recovers only
57.1% of those values at the median. All 27 models have concrete existing-source
image pairs with identical complete exposed representations but different
correct observed outcomes. Thus the failure already involves lost source
information, rather than only a difficult new arrangement of intact primitives.

For example, the first fixed transfer run maps source images 17 and 26 in
public source group 0 to the same full code vector, `[1, 1, 2, 2, 0]`, although
their observed outcomes are 3 and 0. Their visible layout is the same and one
input symbol differs. No deterministic readout of that exposed representation
can answer both correctly.

![Existing source observations with different outcomes and identical exposed codes](source_collision.png)

The reuse term's effect on real training is also checked independently of the
fresh-Adam probes. All nine matched transfer/blocked pairs share initialization,
configuration, source data, and final data RNG state, yet differ in every CNN
parameter block after full training. Parameter changes therefore occurred,
but they did not establish useful composition. Seven of nine transfer/ordinary
pairs retain exactly the same primitive code map.

All 27 encoders already merge primitive values at step 4,000, before the final
250 ordinary source updates. The seven source prototype codes stay exactly
unchanged through that final phase in 26 runs. The final fitting phase is
therefore not the sole origin of the missing distinctions.

The source prototype assignments also become highly concentrated under the
temperature-one softmax used in the straight-through backward estimator:
median peak approximately 0.9999999, despite the primitive collisions. A
positive rescaling of leaf logits leaves the hard forward codes unchanged but
can suppress this surrogate Jacobian. The observed concentration is consistent
with the small encoder gradients and an optimization problem; it is not a
controlled demonstration that saturation caused every failure. Concentration
alone would not be a failure if all seven meanings had been recovered.

The prescribed CNN has enough capacity to distinguish these seven patterns:
an identity convolution channel and linear nearest-prototype classifier can
separate them under the bounded noise, and the true binary tables solve the
algebra. This is an analytic capacity observation, not an oracle initialization
or additional trained condition. The experiment shows failure of this training
recipe at its fixed budget; it does not separate the objective's potential
from the difficulties of optimizing its discrete representation.

[Source diagnostics and collision certificates](../../../results/encoder_composition_20261103/posthoc_source_diagnostics.json) ·
[Summary plot](summary.png) · [Runtime environment](../../../results/encoder_composition_20261103/runtime_environment.json) ·
[Frozen-bundle reproduction](REPRODUCING_FROZEN_BUNDLE.md)
