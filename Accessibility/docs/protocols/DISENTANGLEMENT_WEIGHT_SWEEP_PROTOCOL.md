# Disentanglement regularization strength sweep

Objective: test whether insufficient regularization strength explains the earlier
joint-training results. [User handoff](../../resources/weight_sweep_handoff.md).
Run the complete three-seed smoke sweep first. Preserve negative results and separate
factor separation from unseen-interaction usefulness. This is not a rerun of the
five-experiment campaign and does not claim a population-optimum guarantee.

## Worlds, matching, and reuse

Seeds0/1/2, five-dimensional codes, the existing width64 three-hidden-layer encoder,
batch256, pool16,384, AdamW learning rate0.001, weight decay0.0001. The base objective
is the existing normalized logdet cross-view loss plus SIGReg(weight0.1).
Every compared weight within a world/seed has the same starting encoder, input
normalization, pool, minibatch sequence, augmentation/noise, and training budget.
The graph and unknown scalar functions remain fixed across weights within each world.
Original-world families remain tanh/erf/rational for seeds0/1/2; family-specific
inference is not possible with one independent world per family.

- **Historical:** the same verified5,000-step checkpoints, then2,000 joint updates.
  Ordinary continuation and D/E atλ0.1 reuse the completed campaign's checkpoints
  and identical head evaluations. This remains joint fine-tuning, not joint
  regularization from the first pretraining update.
- **Original observations:** fresh encoders from the common random initialization,
  trained5,000 updates. The zero-weight endpoint is reused from the identical prior
  run. The inputs contain five monotone cubic univariates and five observed cycle
  interactions, followed only by dense linear mixing and independent noise. The
  same five absent edges remain absent. No checkpoint from another mechanism is used.
- **Sparse control:** five monotone cubic univariates, each with two private
  observation channels. The decoder has distinguishing sparse dependency footprints.
- **Dense control:** the identical univariate cubics with a dense full-rank linear
  mixing, matched to the sparse matrix's singular values. Its third-Hermite tensors
  are diagonal in true Gaussian coordinates, with nonzero cubic signals for all axes.

Both controls use fresh5,000-step encoders and static noisy views. Their original
inputs do not contain pair interactions; they use the same auxiliary observation
head mechanism as the historical world for the secondary interaction diagnostic.
This extra head information is explicit. Only the original-observation world tests
reuse from interactions already present in JEPA's pretraining inputs. The controls
satisfy observation assumptions, not a guarantee that an unrestricted encoder will
reach the desired representation. Known factor count and Gaussian latent law are
benchmark priors. Factors and graph are never used to fit or select the methods.

## Penalties and weights

L=L_base+λL_disentangle, λ in{0,0.01,0.1,1,10,100}. Zero weight is one common run,
with raw, official frozen DSReg, and higher-order post-hoc evaluations.

D retains the differentiable local-ridge Jacobian L1 penalty: gradients through
codes and the solve, with detached neighbor indices. It is a DSReg-like extension,
not the official frozen rotation optimizer. E retains residualized third-Hermite
tensor off-diagonal energy divided by total energy plus the frozen singular-value
floor barrier. D/E also receive matching optional post-hoc alignment.

Historical E uses the designated cubic anchor; the other historical channels do
not generally have diagonal H3 tensors. Original and control E use **all observation
channels**, which do have compatible population cubic tensors in Gaussian factors.
The historical floor is exactly the prior starting-checkpoint floor. For fresh
training, the floor is0.5 times the matched ordinary-JEPA endpoint spectrum, fitted
without labels. This avoids treating arbitrary random-initialization moments as the
reference. It adds a baseline-derived scalar-spectrum prior, not a factor teacher.
Every weight starts from random initialization in those worlds; the baseline's
encoder weights are not used to initialize joint runs. The already-required ordinary
JEPA run supplies this frozen reference for all E weights in that seed/world.

At each common starting checkpoint measure both penalties' parameter-gradient norms
against the **full base loss gradient**, on16 identical training batches. Retain raw
norms, ratios, cosine alignment, and losses. Across three seeds take the median unit-
weight ratio r. If the raw positive grid fails to span relative strengths0.1 to10,
add weights0.1/r,1/r,10/r (deduplicated). Keep the entire raw grid as well. This rule
uses no factors, targets, or downstream performance. Gradients describe a checkpoint;
they are not an assurance about the entire optimization trajectory.

## Independent signal safeguards

A zero tensor or lost unfolding rank costs at least2 under E's guarded penalty;
a rotation of the reference tensor costs at most1. This excludes moment annihilation
as a global minimizer of that penalty alone, not of the entire weighted objective,
and does not establish population factor identification.

The saved previous three E runs pass their original point-estimate floor checks.
That differs from the handoff's statement that earlier checks failed. Preserve both
this fact and the new stronger tests; do not retrospectively change old results.

For **every** weight, including zero and D, measure all tensor singular values and
off-diagonal/total energy on independent validation and test pools of8,192 each.
Use a separate normalization split, then divide each diagnostic pool into two
independent halves in the same coordinate frame. Each half has32 residual-permutation
null tensors. The smallest observed singular value must exceed the95th percentile
of the **largest** null singular value in both halves. This conservative finite-
sample noise screen is not an exact p-value or a confidence bound. Failing it can
mean weak or unresolved signal; it does not prove population annihilation. E is
valid only if this screen AND the original frozen floor pass. Report both separately.

## Split discipline and unlabeled selection

Preparation fits ordinary baselines and freezes gradients/floors. All weight runs
then finish training and produce unlabeled diagnostics. A separate CPU job freezes
`selection.json` **before** new head fitting or downstream target evaluation begins.
Test diagnostics are saved separately and never read by this selector. Existing
historical results were known when designing the grid; confirmation must use fresh
independent seeds.

Prespecified candidate gates, all three seeds:

- Code covariance rank5, smallest eigenvalue≥0.5, covariance RMSE≤0.2.
- Raw sliced characteristic-function Gaussian discrepancy≤0.005.
- A common fixed256-tanh observation decoder has validation MSE no more than1.1 times
  the zero-weight baseline. It is an information-accessibility proxy, not a test of
  information preservation under arbitrary nonlinear readouts.
- At least20% lower method-specific unlabeled penalty than zero weight.
- E additionally passes both signal safeguards.

Among eligible weights choose the lowest mean validation penalty (ties: lower
weight), at most one per method/world. The Jacobian validation estimator uses128
anchors/neighbors, identical across weights; training remains32/32. These thresholds
are declared before results, not tuned to retain a favored weight. Both E and D may
have no eligible weight. All weights are evaluated and reported regardless.

## Frozen representation evaluation

Reuse the previous head/readout implementations and budgets: shared endpoint moments
(primary, explaining the historical0.0096/0.785/0.254 numbers), neural shared scalar
functions, fixed tanh products and the compact multiscale-tanh bank. No fitted head
sees the true factors or hidden pair graph. Freeze/hashes precede evaluator targets.

Primary noisy label budget128 training plus128 validation, five paired noise draws;
secondary32/512 and16,384-noiseless approximation diagnostic; independent test8,192.
All methods share task examples, labels and noise within seed. Head fitting uses
8,192 unlabeled examples, validation2,048, normalization4,096 and2,000 updates.
Raw joint codes and optionally aligned codes are reported separately.

Report true-factor axis error (evaluation-only sign/permutation), linear and fixed
nonlinear factor-extraction MSE, pair-product MSE, observed/unseen interaction MSE,
JEPA alignment/Gaussianity/covariance, identifying-signal energy/spectrum, and gradient
ratios. A nonlinear probe is not mutual information. Summarize noise/tasks within
seed, then form paired95% Student-t intervals over independent seeds. Three seeds
are exploratory; retain all failed/divergent runs and disclose missing pairs.

## Decisions, artifacts, and execution

Plot factor error, unseen MSE and signal strength versus weight; include zero and
post-hoc baselines. Symmetric-log axes include zero explicitly. For a selected
candidate, a meaningful smoke gain requires20% lower mean axis error and0.05 lower
mean unseen MSE than matching post-hoc recovery, both changes negative in every seed,
and independent test validity gates. This is a screening rule, not significance.
Only historical/original worlds can trigger approximately20 independent confirmatory
seeds; controls diagnose assumptions. Candidate weights remain the previously locked
unlabeled choices. No replacement weight is selected using downstream targets.

The report records candidates satisfying the screen in `confirmation_candidates.json`.
Confirmatory execution is conditional on those smoke results; no confirmatory run is
submitted with the initial sweep. Follow the user's submit-and-stop preference for
this submission. Subsequent inspection can carry out the authorized confirmation if
the criteria are met; no extra permission is required merely for that condition.

Preserve checkpoints, per-seed arrays, actual weight lists, raw gradient measurements,
failure logs, source hashes and all configurations under ignored
`Accessibility/results/weight_sweep_v1/`. Worker groups request10 minutes for preparation
and20 for training/evaluation, using measured prior stage runtimes plus a buffer;
CPU planning, selection and reporting request5 minutes. Three array tasks may run
concurrently. No scientific settings are relaxed to fit the wall-time limits.
