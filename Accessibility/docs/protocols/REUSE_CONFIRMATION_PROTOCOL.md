# Reusable interaction learning: confirmation and diagnosis

[User handoff](../../resources/reuse_confirmation_handoff.md). This specification is frozen
before new downstream outcomes are inspected. The completed campaigns supply methods
and runtime estimates; their worlds are excluded from confirmation.

## Design and execution

Run three implementation-check worlds (seeds 1000–1002), then 24 independent worlds
(2000–2023). Experiment A and B run independently on identical worlds. C uses matched
variants of those worlds. Confirmation depends on execution, finite-output, pairing,
feature-width, and no-label-selection checks; no favorable downstream MSE is required.
Smoke worlds never enter confirmation statistics. Submit the dependency chain and
return, following the user's submission preference. No architecture or regularizer
sweep is included.

Declared collapsed-feature outcomes are retained and do not block confirmation on
performance grounds. Missing primary-method results prevent a positive confirmatory
claim; they are never silently dropped to claim success.

Each seed supplies a shared-function world and a paired edge-specific negative
control. There are 24 independent seeds, not 48 independent observations for a paired
control comparison. Families tanh, erf, rational, and mixed are balanced six each;
unknown slopes and signed mixture weights vary independently across worlds. A random
five-cycle determines five observed pairs and five absent pairs. Interaction
coefficients have random signs and magnitudes 0.5–1.5, global strength is 0.5–1.5,
and observation noise is 0.02–0.2. All choices precede fitting and are shared across
methods. Family assignment does not depend on method.

Observations are a dense linear mixture of five monotone cubic univariates and
the observed pair functions, with independent noise in each static view. No nonlinear
map follows the mixing; absent pair mechanisms are exactly absent. All 16 observation
coordinates are available to JEPA, ICA, and the heads. The unknown monotone additive
core preserves noiseless identifiability, but is favorable benchmark structure.
Factor cardinality five and synthetic Gaussian factors are supplied assumptions.
Held-out *mechanisms* are distinct from unseen latent-value support.

The negative control assigns independent endpoint functions to each pair. Absent-pair
functions never affect any observation. It deliberately violates shared-function
identifiability; failure is useful and does not trigger optimization changes.

## A: oracle-coordinate mechanism confirmation

Use the existing shared-moment and shared-neural heads, non-shared pair network,
generic observation-prediction network, four fixed dictionaries (tanh, spline,
Hermite, random), observation-fitted rank-ten projections, and full dictionary.
Add fixed ten-feature tensor heads from individual predefined dictionary components;
these expose every pair even when it has no observation signal. Select one fixed
head from the declared library by lowest **unlabeled observation-validation MSE**,
with name as deterministic tie-breaker. Freeze this choice before target evaluation.
Report every candidate and the selected baseline. No supervised feature selection.

The strongest matched-width fixed method in the earlier oracle worlds was
`fixed_tanh10` (0.1308 versus roughly 0.99–1.01 for compressed banks). Lock it as
the primary comparator for both shared heads; the richer selected fixed library
is an additional robustness comparison. The full dictionary is a capacity reference,
not a width-matched method. `shared_moments` learns coefficients in a fixed four-tanh
bank; it is not a freely learned neural function family.

All compact heads expose ten features. Downstream features receive identical
reference-split covariance normalization and coefficient-norm bound two. Report
actual feature rank, parameter counts, and fit times; this is not equal-FLOP training.
The oracle factor coordinates are supplied inputs for A, not factor-regression
targets or supervision of the scalar functions. No graph, coefficients, true scalar
functions, or interaction targets enter head fitting.

Primary endpoint: unseen-pair MSE at **128 training plus 128 validation labels**,
matching the earlier experiment (256 total labels). Also evaluate 16, 32, 64, 512
training labels with equal validation counts, plus 16,384 noiseless labels as a
separate approximation diagnostic. Ridge selection uses only each method's allocated
downstream training/validation labels after all representations and heads freeze.
Five paired label-noise draws have variance 0.1. Average tasks and noise within world.

Use paired world-level Student-t intervals. The two primary comparisons use 97.5%
intervals, providing Bonferroni 95% simultaneous coverage. A head succeeds only if
its upper endpoint is below zero and mean MSE reduction is at least 0.02. Secondary
comparisons, family breakdowns, curves, and negative controls use descriptive 95%
intervals. Do not promote a favorable secondary comparison to the primary result.

## B: representation diagnosis

Train the existing width-64 JEPA for 5,000 updates on 16,384 paired examples, batch
256, AdamW learning rate 0.001, logdet plus SIGReg at the existing weight 0.1.
Freeze before fitting the existing DSReg and higher-order recovery. ICA fits both
views of the identical encoder pool, uses all observation channels, and selects five
components by the existing unlabeled non-Gaussianity criterion. Persist convergence
diagnostics. Existing recovery/calibration budgets and head budgets are retained.

Evaluate raw JEPA, higher-order JEPA, DSReg JEPA, and ICA, each with and without
percentile-to-Gaussian normalization fitted on a separate unlabeled calibration split.
Two further conditions use supervised diagnostics:

- Orthogonal Procrustes rotation, minimizing factor error on disjoint map-fit data.
  This estimates the best orthogonal correction; it does not optimize downstream MSE.
- A fixed two-hidden-layer width-64 tanh decoder, trained 3,000 updates on 16,384
  code/factor examples and selected using 4,096 separate factor-validation examples.

Neither diagnostic map sees head-training, label-training, label-validation, or test
examples. Both are explicitly supervised and do not establish deployable unsupervised
corrections. Every condition receives the same shared heads and fixed comparisons.
Datasets, targets, noise draws and budgets match A. The primary JEPA diagnostic is
the already-used higher-order recovery; report all other corrections without selecting
a downstream winner. A closure of at least half the mean raw-JEPA/oracle gap is called
substantial; report paired differences too. Accurate supervised factor decoding is
defined descriptively as held-out factor MSE at most 0.05. A failed decoder is not
evidence of irreversible information loss.

## C: incident evidence and the conditional population bound

Reuse A's ordinary shared condition. Add four paired conditions: factor-zero incident
coefficients multiplied by 0.2; those incident edges removed entirely; a disconnected
three-node path plus a separate edge; and all coefficients doubled. The disconnected
graph is a subset of the original cycle: all five reserved pairs remain absent.
Keep all additive
channels. Isolating a node removes evidence about its interaction function without
destroying identifiability of its primitive coordinate. Record the original five
absent pairs as well as each variant's actual absent set. The disconnected world
has positive incident evidence at every node, testing that connectivity is unnecessary.

Use only oracle coordinates for this test. Read the supplied
[population proposition](../../resources/reuse_loss_theorem.md); no new novelty claim is made.
For population-centered unit scalar functions calculate squared correlations α_i,
incident coefficient energies γ_i, pair approximation risk R_ij = 1 − α_i α_j,
and L_pair = Σ_observed ||b_ij||² R_ij. Compare absent-pair risk with
min(1, L_pair/min(γ_i,γ_j)) where both endpoints have positive evidence.
L_pair is the *optimal pair projection error with an exact additive branch*, not
the noisy training objective. Population normalization is recomputed by quadrature;
coefficient energies account for that normalization. Compare 128 and 256 quadrature
nodes for sensitivity. Zero-evidence pairs receive no finite guarantee.

The population formula and bound do not apply directly to finite-label estimation
error or non-product JEPA coordinates. Compare their trends with separate large-label
and finite-label measurements. Preserve failures and negative controls. Fixed basis
approximation limits and neural fitting failures are alternative explanations when
greater evidence does not help.

## Artifacts and resources

Preserve per-world configurations, checkpoints, frozen head states, task/noise hashes,
raw arrays, plots and all outcomes under ignored `Accessibility/results/reuse_confirmation_v1`.
Generate the three requested reports separately for smoke and confirmation.
GPU workers request 5 minutes for A, 15 for B, and 5 for C; previous comparable jobs
took about 52 seconds for two oracle worlds and 512 seconds for a larger learned-code
comparison. CPU gates/reporting request 5 minutes. Use three concurrent tasks per array
where scheduling permits. Adjust execution limits if implementation checks show the
estimate is inadequate; do not change scientific settings to fit a time limit.
