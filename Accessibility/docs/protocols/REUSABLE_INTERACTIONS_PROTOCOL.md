# Reusable interaction functions: bounded submission

The [handoff](../../resources/reusable_interactions_handoff.md) asks whether observable
interaction signals identify scalar functions that can be recombined for absent
pairs. This submission contains the supplied reproduction, a three-seed
finite-label oracle pilot, a three-seed learned-coordinate pilot, and three
saved-checkpoint diagnostics. No encoder is trained. Twenty-seed expansion and
Stage C require subsequent review; neither is automatically submitted.

## Reference and scope

Both supplied ZIPs have SHA-256
`3631da18c736dca598525f804dca1357dd94122158b8b940688bad8b7a2a0dc0`.
All 30 internal hashes and ZIP CRC verified. Four unchanged scripts are under
`vendor/reuse_reference`. The Slurm reference job runs the three mathematical
controls and unchanged twelve-seed population pilot, compares its summaries to
`resources/reuse_reference_expected.json`, then adds finite-label evaluation
on its first three worlds. This is the original Gaussian-CDF Fourier bank,
not the subsequent odd-tanh experiment. The cited approximately .0015 is a
population approximation error with known candidate scalar modes, not evidence
about learned JEPA coordinates or finite labels.

The new simulator has five independent Gaussian factors, five randomly relabeled
cycle edges and five absent edges. Its unknown scalar functions are independently
drawn mixtures of four tanh functions, slopes uniform on [.5,3.5] and Gaussian
coefficients, normalized by 128-point Gaussian quadrature. Functions are odd.
A random dense linear mixture of additive effects and the five active pair
products forms 16 observable channels; independent noise is added afterward.
All candidate pairs enter fitting. The graph, coefficients, factors, and targets
are not inputs to any head-fitting routine.

The old frozen five-factor JEPA checkpoints are reused. The new observable
channels are **auxiliary simulator measurements**. The historical renderer used
to pretrain those checkpoints was not restricted to five pairs. Therefore this
pilot cannot establish that the whole procedure learns reusable interactions
from its ordinary JEPA inputs. Stage C would be needed for that claim.

All unlabeled and downstream factors have full Gaussian support. Absent
interaction functions are the target distinction; this is not a state-support
or sign-parity holdout. The separate old-checkpoint diagnostics retain the old
parity splits exactly.

## Fitting and comparisons

Each exposed head has ten coordinates. All ten candidate products are supplied
to each downstream reader; no oracle permutation or known-edge filtering is
used to select five features on learned codes. This avoids leaking recovered
coordinate identities. Downstream readers receive interaction features alone;
the reconstruction additive branch is not an extra downstream feature bank.

- **Primary shared head:** one scalar `1 -> 16 tanh -> 1` network per coordinate,
  shared across its four candidate pairs. A separate coordinatewise additive
  network and linear interaction decoder predict observable channels. Center
  and normalize scalar outputs on actual unlabeled coordinates. A declared
  `1e-6` variance stabilizer is used during neural normalization; final variances
  and downstream covariance spectra are saved.
- **Endpoint-moment reference:** the supplied cross-fitted additive-residual
  estimator adapted to four fixed tanh modes per coordinate. Actual marginal
  whitening precedes endpoint Gram eigendecomposition. This learns scalar
  spaces without receiving graph labels; it is distinct from neural prediction
  training and is not relabeled as DSReg.
- **Fixed baselines:** ten tanh2 products; ten raw products; separately compressed
  tanh, natural-cubic-spline, random-feature, and degree-1/2/3 Hermite pair banks.
  Compression uses reduced-rank prediction of the same observations, after
  residualizing additive effects. It does not use downstream targets. These
  are adaptive linear compressions of fixed dictionaries, stronger controls
  than arbitrary random scalar choices. The concatenated 570-feature bank is
  the larger-capacity reference, with supported rank reported.
- **Generic head:** `5 -> 32 tanh -> 10`, with the same additive branch and linear
  observation decoder. Unused dimensions remain part of the head; they are not
  retrospectively dropped based on task performance.

The neural heads use 2,000 Adam updates, learning rate .002, batch 256, no weight
decay; validation every 100 updates selects the checkpoint on its declared
unlabeled objective. Fit/validation/reference sizes are 8,192/2,048/4,096.
Training normalization uses the first 1,024 reference inputs; final scalar
normalization uses all 4,096. The primary objective is observation prediction;
alignment-only and prediction plus .1 alignment are separately named ablations
for both neural architectures. Paired factors have correlations
(.9,.7,.55,.4,.15), matching the old JEPA world. The order regularizer is absent.

A common linear observation decoder on each frozen head plus a common additive
bank supplies comparable validation reconstruction errors, including for
alignment-only heads. It cannot alter the exposed head. All models, projections,
normalization and decoders are saved and hashed before downstream targets open.

## Ablations and readers

All eight scenarios run on oracle and recovered coordinates: reusable signal;
zero interactions; edge-specific unrelated scalar functions; removal of every
signal involving factor zero; strengths .25 and 2 versus default 1; noise
standard deviations 0 and .5 versus default .1. Removing factor zero here
removes its auxiliary identifying signal, not information already present in
the frozen historical encoder. Unrelated-edge targets use independently drawn
endpoint functions for every pair. This deliberately violates reuse.

Raw JEPA and recovered coordinates with an independently fixed .2-radian
orthogonal perturbation run the normal reusable condition. Recovery, raw and
perturbed conditions share checkpoints, factors, measurements and label noise.
Oracle conditions use the same simulator seeds. No oracle result selects a
learned-coordinate architecture or hyperparameter. Poor-recovery seed 1 is
retained, not replaced.

Train/validation label budgets are 32/32, 128/128 and 512/512, with five shared
noise repetitions of variance .1. An additional 16,384/16,384 noiseless-label
fit estimates finite-sample approximation error within the same reader class;
it is not an exact population optimum. Independent test size is 8,192. Targets
include all ten pairs, reported separately for the nominal five observed and
five absent edges. Null/missing-factor scenarios remove additional edges but
retain that grouping for matched comparisons.

Readers use affine ridge with coefficient norm at most 2 in the actual
reference-whitened feature frame. Ridge is source-validation selected from
{0,.0001,.001,.01,.1,1,10}. Covariance directions below `1e-8` times the largest
eigenvalue are explicitly removed and ranks/spectra saved. This rank rule
applies to all methods; a reduced-rank result is not described as retaining
its nominal width. No downstream labels choose normalization or representation.
Task/noise means are computed within seed; uncertainty and comparisons use
independent seeds. Three-seed intervals are exploratory and imprecise.

Primary comparisons: shared neural prediction versus each matched-width fixed
compression and generic prediction, recovered coordinates, unseen pairs,
128+128 labels. Report all comparisons and absolute errors; do not select a
favorable fixed baseline. Endpoint moments and oracle coordinates distinguish
optimization/model mismatch from coordinate quality. No automatic significance
or expansion gate is inferred from this small pilot.

## Old-checkpoint diagnostics

Use saved seeds 0–2 and their exact recovered codes, parity inputs, 60 targets,
five noise repetitions, budgets and norm bound. Compare existing selected and
hard heads in their original Gaussian frame, actual-whitened versions of those
same frozen heads, a hard pair-bank head refitted in actual covariance, and
three modes allocated to each of ten pairs. Refitting residualizes the bank
against retained primitives, uses the supported actual covariance subspace,
and minimizes paired squared alignment with an exact eigensolver. All final
actual-geometry variants whiten the entire exposed frame, including primitives.
Original-frame baselines must numerically reproduce stored risks. Changing
reader geometry is explicitly part of the scale diagnostic, not a retroactive
repair or replacement of the previous results.

## Execution and artifacts

Slurm uses account `compute2-myu`; oracle/learned arrays request one GPU each,
with at most two simultaneous tasks. CPU reference/diagnostics use four cores.
A frozen source snapshot and SHA-256 manifest accompany submission. GPU pilots
wait for the supplied reference reproduction; the learned pilot also waits for
the oracle array to finish successfully. The report runs after completion or
failure and marks missing outputs. Dependency failures cancel dependent pilots.
No result polling or post-submission experiment expansion is part of this turn.

Outputs, logs, checkpoints, arrays, snapshots and generated reports live under
`Accessibility/results/reusable_pilot_v1/`, already gitignored. The generated
`REUSABLE_INTERACTIONS_RESULTS.md` reports current completion, paired uncertainty,
label curves and links to raw arrays. Failed jobs are retained rather than
silently retried with altered scientific settings.
