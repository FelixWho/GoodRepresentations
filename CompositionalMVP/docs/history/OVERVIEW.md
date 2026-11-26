# CompositionalMVP: what makes a learned representation good?

## Overarching research goal

**We are trying to find a feasible, theoretically meaningful wedge into the
fundamental question: What makes a learned representation good?** Our focus is
self-supervised representation learning, particularly JEPA/LeJEPA, and properties
that are mathematically well-defined, useful, and potentially enforceable through
training objectives.

**Disentanglement, compositionality, interaction structure, and accessibility of
information are candidate properties, not fixed ultimate objectives.** This
folder's name reflects an exploratory research direction. We do not need to solve
compositionality in full, prove that it is always desirable, or assume every good
representation must disentangle its variables.

A successful contribution would combine:

1. A precise, testable hypothesis about a desirable representation property.
2. A theorem or counterexample explaining when it emerges, fails, or matters.
3. A practical consequence, such as a regularizer, a useful application of an
   existing method, or a better evaluation criterion.

Our main bottleneck is formalization. A narrow theorem, counterexample, and
minimal numerical experiment can be more valuable than a large campaign with
unclear guarantees. Conceptual insight matters more than mathematical machinery
for its own sake.

## Questions and preferred setting

We distinguish retaining information, separating variables, exposing their
interactions, and reusing structure on new combinations. Each requires its own
definition and evidence. In particular, good reconstruction or beating an affine
prediction bound does not establish compositionality, and disentanglement does
not automatically guarantee generalization to unseen combinations.

The preferred setting is LeJEPA-style training with multiple augmented views:
unknown primitives learned without factor labels, interventions, a supplied
primitive decomposition, or observed composition triples. Prefer mask-free
methods where feasible and no temporal prediction requirement. Synthetic ground
truth is appropriate for evaluation. Historical benchmarks that use extra
structure or task supervision test narrower questions and must be labeled as such.

Prioritize what successfully optimized objectives can guarantee, including at
the population optimum. Weak gradients or failed training are diagnostics, not
evidence that the optimum lacks the desired property. For generalization claims,
state the downstream function class and distribution shift; for a regularizer,
check coordinate changes, degenerate encodings, and unconstrained readouts for
shortcuts. Specify whether the desired property depends on a coordinate system.

The preferred immediate direction is **what LeJEPA objectives imply about a
restricted notion of composition or simple-readout accessibility**: can equally
optimal representations behave differently, and what minimal extra constraint
distinguishes them? Other candidates are quantitative generalization guarantees
from approximate factor recovery, and reconstruction-free interaction recovery
beyond DSReg. Restricted polynomial features and teacher reconstruction can help
study accessibility, but are not themselves evidence of reusable composition.

For any next proposal, specify the setting, mathematical property, failure case,
positive result, and distinguishing experiment. Start with two or three latent
variables where possible and choose one precise question. Check prior work before
claiming novelty; neither generic invertible-reparameterization arguments nor an
existing interaction result renamed for JEPA is enough. The full working guidance
and prior-work leads are in [AGENTS.md](../../../AGENTS.md).

## Existing experiments and proposals

The material below records exploratory work, including negative results and
benchmarks with stronger assumptions than the preferred setting. It does not
establish a general method for learning compositional representations. Earlier
proposal reviews establish neither empirical success nor a mandate to continue
that direction. The research goal above guides future work.

**Unimplemented proposal: learn representations by executing shared programs.**
[Proposal](SHARED_PROGRAM_ENCODER_PROPOSAL.md) ·
[final separate-agent review](../reviews/SHARED_PROGRAM_ENCODER_REVIEW_2.md) ·
[review history](../reviews/SHARED_PROGRAM_ENCODER_REVIEW_LOG.md).
The complete-image reader supplies discrete dictionary choices to learned,
globally shared programs. Their executed states are the exposed encoder
representation. Reconstruction and a nonconstant argument cost create pressure
to compute relationships using existing arguments. Compact entangled codes
remain possible, so success requires independently recombined intermediate
states to work in actual downstream encoder operations. Two separate-agent
review rounds resolved the proposal's blocking methodological issues. This is
a testable structural hypothesis, not an empirical success claim. No
implementation or experiments have run for this proposal.

**Earlier Matryoshka proposal and cancelled campaign.**
[Proposal](../../MATRYOSHKA_COMPOSITION_PROPOSAL.md) ·
[final separate-agent review](../reviews/MATRYOSHKA_COMPOSITION_REVIEW_2.md) ·
[review history](../reviews/MATRYOSHKA_COMPOSITION_REVIEW_LOG.md).
A complete-observation reader learns codes that a shared combining cell uses
recursively. Nested reconstruction losses train useful representation prefixes;
the combining cell prevents later coordinates from entering shorter prefixes.
No spatial partition, input masking, known variables, or intervention supervision
is used. The proposal admits compression-only shortcuts and tests actual
computations using independently sourced codes and native compound transfers.
Two formal review rounds reached no remaining proposal issues. The
[implementation](MATRYOSHKA_IMPLEMENTATION_NOTES.md) has now passed its
[independent audit](MATRYOSHKA_IMPLEMENTATION_AUDIT.md), including actual
Matryoshka-loss updates to the encoder beyond weight decay, exact prefix
truncation, and positive and negative evaluator controls. The
[frozen campaign](../evidence/matryoshka_20261104_solver_v2/manifest.json) specified four simulated
observation families, nine conditions, and five seeds. The campaign and its
diagnostics were [cancelled by the user](../evidence/matryoshka_20261104_solver_v2/CANCELLED.json)
on November 5, 2026. Saved results remain available. The historical
[report](../evidence/matryoshka_20261104_solver_v2/REPORT.md) was not finalized after
cancellation and must not be used as a live progress indicator.
Software verification is not evidence
that training discovers reusable compositions. A source-only probe solver needed
more iterations after the first model finished training. The
[numerical amendment](MATRYOSHKA_SOLVER_AMENDMENT.md) passed an
[independent review](MATRYOSHKA_SOLVER_V2_AUDIT.md); the trained model was imported
exactly, with unchanged objectives and acceptance thresholds.
The [first completed result was independently replayed](matryoshka_first_run_verification_v2.md)
without integrity issues. That model improves reconstruction but fails the full
composition criterion. This single result is not a five-seed or campaign-wide
conclusion. No campaign, evaluation or monitoring jobs are authorized to resume.

**Earlier spatial proposal, superseded by the Matryoshka revision above.**
[Proposal](GENERAL_IMAGE_COMPOSITION_PROPOSAL.md) ·
[final separate-agent review](../reviews/GENERAL_IMAGE_COMPOSITION_REVIEW_4.md) ·
[review history](../reviews/GENERAL_IMAGE_COMPOSITION_REVIEW_LOG.md).
Four review rounds reached no remaining proposal issues. A shared recursive
encoder combines local image features through learned linear terms and
cross-input products. Ordinary regional prediction and agreement across
groupings may encourage composition indirectly, without supplied variables,
factor counts, symbolic grammar or intervention supervision. Frozen tests
require nonlinear compound summaries to be consumed at successive encoder
merges, including unseen combinations and nuisance-changing transfers.
Approval concerns a falsifiable hypothesis; empirical success is unproven.
No implementation or experiments have run for this proposal. The required
execution manifest remains to be frozen. The earlier finite symbolic proposal
below remains a scoped benchmark baseline.

**Reviewed proposal for joint code and rule learning.**
[Proposal](JOINT_CODE_RULE_LEARNING_PROPOSAL.md) ·
[final separate-agent review](../reviews/JOINT_CODE_RULE_REVIEW_3.md) ·
[review history](../reviews/JOINT_CODE_RULE_REVIEW_LOG.md).
Three review rounds reached no remaining proposal issues. The proposed learner
jointly infers anonymous primitive assignments and shared rule tables from
source outcomes, then repeatedly trains the actual CNN to realize those
assignments. It replaces the old numerical objective and keeps hard deployed
composition tests. Uniform-prior, one-pass and total-cost gradient comparisons
separate possible explanations. No implementation or experiments have run.

**Remaining primitive recovery: training, optimization, and structure.**
[Completed diagnosis](../evidence/encoder_composition_remaining_20261104/REPORT.md) ·
[fixed protocol](../evidence/encoder_composition_remaining_20261104/PROTOCOL.md) ·
[verified completion](../evidence/encoder_composition_remaining_20261104/completion_verified.json).
All 27 new gradient runs completed. Doubling reuse training leaves median
primitive recovery at 71.4% and raises unseen compound accuracy from 23.1% to
24.8%, with no full composition passes. Matched nonmerging structure guarantees
100% primitive recovery but also yields no composition passes. A separate
source-only finite solver infers codes and tables without primitive labels or
operation formulas, realizes them in the original CNN, and passes every
structural test in all three renderers at near-zero unchanged loss. This
supports an optimization failure under this benchmark's strong supplied
structure; it does not establish a general learner or added value from reuse.

**Confidence saturation and its control:**
[merge diagnosis](../evidence/encoder_composition_merge_diagnosis_20261104/REPORT.md) ·
[fixed comparison protocol](../evidence/encoder_composition_confidence_20261104/PROTOCOL.md) ·
[completed comparison](../evidence/encoder_composition_confidence_20261104/REPORT.md).
Nine matched reruns cap leaf confidence while preserving the original numerical
objective, initial weights, source data, and training budget. Primitive recovery
under fresh noise improves in eight of nine pairs; the median rises from 57.1%
to 71.4%. Median unseen compound accuracy rises from 19.5% to 23.1%, and transferred
state accuracy at the root rises from 14.1% to 15.2%. Neither condition passes
the complete composition criterion in any run. Confidence control helps
primitive discovery but is insufficient to establish reusable composition.

**Reusable compound states inside the encoder:**
[proposal](../../ENCODER_COMPOSITION_PROPOSAL.md) ·
[final independent review](../reviews/ENCODER_COMPOSITION_REVIEW_3.md) ·
[revision history](../reviews/ENCODER_COMPOSITION_REVIEW_LOG.md) ·
[implementation audit](../../ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.md) ·
[completed report](../evidence/encoder_composition_20261103/REPORT.md) ·
[independent output replay](../evidence/encoder_composition_20261103/postrun_audit.md) ·
[source diagnostics](../evidence/encoder_composition_20261103/posthoc_source_diagnostics.md).
The model constructs part and compound codes inside the encoder. Frozen
semantic, unseen-nesting, state-transfer, and necessity tests check composition
beyond primitive recovery or downstream solver reuse. A matched ordinary-loss
control tests the added objective separately. Three reviewed revisions reached
approval with explicit visual-grammar assumptions. The implementation passed
19 independent tests, including actual reuse-only encoder updates, and all
21 full-corpus reference checks. All 27 fixed-budget runs completed; none of
the nine runs in any condition passes the composition criteria. Median unseen
compound accuracy is 19.5% for transfer, 19.2% for ordinary prediction, and 19.5% with the transfer
gradient blocked to the visual reader. Reuse gradients reach and change the
visual encoder, but the exposed codes merge primitive values and do not learn
the required shared semantic algebra. No compositionality benefit is established.

**Reviewed proposal for training the image encoder through reuse:**
[proposal](../../ENCODER_REUSE_PROPOSAL.md) ·
[final independent review](../reviews/ENCODER_REUSE_REVIEW_3.md) ·
[revision history](../reviews/ENCODER_REUSE_REVIEW_LOG.md).
Three review rounds resolved the proposal's blocking issues. The
[implementation audit](../../ENCODER_REUSE_IMPLEMENTATION_AUDIT.md) then accepted
the code after 53 tests, including reuse-only updates through the actual
encoder optimizer. The [completed campaign report](../evidence/encoder_reuse_joint_20261103/REPORT.md)
and [independent output replay](../evidence/encoder_reuse_joint_20261103/postrun_audit.md)
show that reuse training makes the encoder's own coordinates directly usable
for new compositions (NMSE 0.054 versus 0.996 for ordinary prediction).
After DSReg, ordinary prediction scores 0.048 versus reuse's 0.053; the
prespecified full success criteria are not met.

**Image-based DSReg plus functional reuse MVP:**
[setup](IMAGE_DSREG_MVP_PLAN.md) · [results](../../IMAGE_DSREG_MVP_REPORT.md).
Whole-image encoders receive no factor values, masks, assignments, or true
variable count. DSReg exposes variables with mean test \(R^2=0.969\); frozen
learned mechanisms then reuse multiplication twice on new three-variable
products. Product NMSE remains 0.163, failing the 0.05 accuracy target. The
report separates useful reuse evidence from this end-to-end accuracy failure.
The encoder was frozen before reuse learning: this is a downstream control and
does not test whether reuse gradients improve image representations. That
central encoder-learning experiment remains outstanding.

**Direct functional reuse objective:**
[Frozen mechanisms and new compositions](COMPOSITION_TRANSFER_OBJECTIVE.md)
specifies a support/query transfer objective with local input interfaces.
Exact multi-input tests learn unknown operations and recombine them on new
tasks, with trivial-solution and insufficient-data controls. These are finite
objective checks, not trained image-encoder results.

**Objective research and counterexamples:**
[Review of reusable-composition objectives](../reviews/REUSABLE_OBJECTIVE_REVIEW.md) checks
the Bengio complexity framework, modular transfer, and conditional mechanism
factorization. The temporal results address disentanglement, not functional
composition.

**Latest diagnosis: longer training and objective shortcuts.**
[Training and representation diagnosis](../reports/TRAINING_DIAGNOSIS_REPORT.md) extends all
48 stronger-teacher students to 16,000 updates. More training improves some
held-out reconstruction scores, while separate-variable recovery remains
inconsistent. Frozen-code readers distinguish retained information from direct
coordinate recovery; square-loophole tests include a negative fitted-function
control.

**Latest: verified stronger teachers, original static objective rerun.**
[Teacher specification](../../BETTER_TEACHER_PLAN.md) ·
[verification and student results](../reports/BETTER_TEACHER_REPORT.md).
All six denoising teachers passed retention/noise gates before the same four
student rules were rerun. No next-step prediction was used.

**Original static encoder objective, now implemented and run:**
[specification](../../STATIC_ENCODER_PLAN.md) · [results](../reports/STATIC_ENCODER_REPORT.md).
This is the same-snapshot, frozen-teacher experiment with shared normalization
and four reconstruction rules. It uses no next-step prediction. The older
experiments described below are forecasting variants and should not be treated
as direct tests of that static objective.

**Broader follow-up:** [seven-world test plan](WORLD_SUITE_PLAN.md) covers
linear motion, coupled springs, a food chain, cubic springs, pendulums,
collisions, and Lorenz dynamics, with two sensor families and independent
data/sensor/training replicates. Its outcome is recorded in
[the world-suite report](../reports/WORLD_SUITE_REPORT.md).

This directory starts a separate experiment. It does not change the SIGReg
experiments. The first question is whether the **no-masking, frozen-target
candidate B** merits further work. It does not implement candidate A's masked
additive-residual objective or the jointly learned-target variant.

## What is implemented

A small nonlinear encoder produces \(K\) bounded continuous primitives,
\(u_\theta(x)\in(-1,1)^K\), with \(K=3\) by default. A restricted decoder predicts a frozen target of the
next observation. The loss is

\[
\mathcal L=
\tfrac12\mathbb E\left[\|P(u(v_1))-T(y)\|^2+
\|P(u(v_2))-T(y)\|^2\right]
+0.1\mathbb E\|u(v_1)-u(v_2)\|^2
+\beta\sum_{i<j}\|w_{ij}\|_2.
\]

Here \(v_1,v_2\) are noisy views of the current sensor reading, with independently
resampled nuisance channels; \(y\) is its next-step sensor reading. **The frozen
target \(T\) is a linear whitening transform fitted on training sensor data,
not a pretrained JEPA encoder.** This isolates the algebraic bottleneck before
adding image perception or target-encoder training. The online encoder receives
sensor values, not ground-truth factor labels.

The bounded output controls scale; it is **not** a finite-information bottleneck.
There is no KL or discrete-code capacity constraint in this pilot.

Five methods share the same 32-unit encoder architecture and bottleneck budget:

| Method | Decoder | Question |
|---|---|---|
| `affine` | Affine function of the primitives | Does composition contribute predictive capacity? |
| `cross` | Affine readout of primitives and cross-products | Main square-free candidate |
| `cross_sparse` | Same, with group penalty \(\beta=0.001\) | Does this sparsity weight help? |
| `quadratic` | Adds squares of the individual primitives | Does forbidding squares help recovery or transfer? |
| `mlp` | Small two-layer neural decoder | Is the restricted algebra preferable to a flexible decoder? |

Total parameter counts are recorded. The MLP decoder is larger; these are
shared-encoder/bottleneck controls, **not parameter-matched models**. Two data-only
controls use the full sensor without compression: persistence and direct linear
regression. They test whether good scores would merely reflect a slow or easily
predicted observed process.

## Worlds and splits

1. **`lorenz_cross`:** Three-dimensional Lorenz dynamics, integrated with RK4 at
   \(\Delta t=0.02\). Observations are a random orthogonal mixture of the three
   state coordinates and their three pairwise products. This deliberately
   favorable sensor is a positive control for the proposed algebra.
2. **`lorenz_dense`:** Same physical dynamics, with three additional squared
   sensor features. This checks sensitivity to the target representation.
   The dynamics have not changed; the measurement/target family has.
3. **`one_factor`:** A scalar bounded deterministic dynamical system, measured
   through powers \(a,a^2,\ldots,a^6\) and a random sensor rotation. This is an
   adversarial shortcut control, not evidence of multi-variable composition.

The Lorenz equations are

\[
\dot x=10(y-x),\qquad \dot y=x(28-z)-y,\qquad
\dot z=xy-\tfrac83z.
\]

They are a reduced convection model, not a general physical simulator. See
[Lorenz (1963), Deterministic Nonperiodic Flow](https://journals.ametsoc.org/view/journals/atsc/20/2/1520-0469_1963_020_0130_dnf_2_0_co_2.xml).

The Lorenz states are sampled as independently reset initial conditions, **not**
sampled from a long attractor trajectory. Training excludes the joint quadrant
where normalized \(s_1>0\) and \(s_2>0\). OOD evaluation uses that quadrant, so
the individual value ranges occur in training but their joint configuration is
held out. Random in-distribution test states and validation states are separate.
One-factor OOD is scalar extrapolation to \(a>0.65\), not compositional OOD.

There are 8,192 training transitions and 2,048 transitions each for validation,
ID test, and OOD test. A single fixed dataset is shared by all methods and seeds.
Seeds vary model initialization/training only. Whitening and input normalization
use training data only. Checkpoints are selected using ID validation MSE; the
OOD test is not used for checkpoint selection or hyperparameter search.
The initial pilot supplies the true latent dimension as a favorable assumption.
The follow-up uses `--primitives 4` for three-factor data. This checks an
overspecified capacity budget; it does not infer the number of variables.

## What to measure

- **ID and OOD next-step NMSE:** mean squared error divided by mean squared
  train-centered target magnitude on the corresponding split. Zero prediction
  has NMSE one. Different splits can have different denominators. This is not
  an error in physical units.
- **Factor alignment:** best permutation matching of squared correlations
  between individual primitive coordinates and the true **next-step** factors.
  Next-step factors are appropriate here because the encoder can absorb the
  deterministic step into its representation. High alignment is only a
  coordinate-recovery diagnostic, not a proof of causality or reusable concepts.
- **Interaction ablation:** zero nonlinear decoder features after fitting.
  Reported separately from retraining the affine baseline.
- **20-step closed-loop rollouts:** feed predicted sensors back into the same
  model; measure sensor NMSE and physical-coordinate MSE. Nuisances are set to
  zero during rollout. There is no multi-step training in this pilot.
- **Seed variability, latent covariance eigenvalues, model sizes, and runtime.**

Low ID error alone is not a success criterion. Evidence worth pursuing would
combine a repeatable OOD advantage over both decoder controls, useful factor
recovery, and stable rollouts; the chosen sparsity weight needs an ablation.
The favorable sensor construction makes an advantage here **necessary evidence
for this implementation, not sufficient evidence for natural data**.

## Controls against misleading conclusions

With a train-whitened target of dimension \(D\), any affine decoder of three
primitives has training MSE per target coordinate at least \((D-3)/D\). This is
0.5 for the six-dimensional target. Beating it certifies nonlinear predictive
capacity, **not semantic composition**. The bound is not automatically the
same number on a shifted test distribution, and is not a bound for arbitrary
nonlinear additive decoders.

The decoder-capacity oracles use the true **future** factors. They check
representability and are explicitly **not forecasting baselines**. In the
one-factor world, choosing

\[
u=(a,a^2,a^4)
\]

and allowing square-free products reproduces all powers through degree six.
It attains zero reconstruction error while using only one underlying variable.
Consequently, even perfect performance on this objective cannot by itself
establish that learned coordinates are separate variables.

Tests check the train/test split, whitening, the tight affine rank floor, the
sensor-family controls, the one-factor shortcut, and an RK4 equilibrium.

## Reproduce

Use the repository's existing virtual environment; no download is needed.
Commands below run from the repository root. Choose fresh output directories;
the runner refuses to overwrite an existing experiment.

```sh
cd CompositionalMVP
../.venv/bin/python -m unittest -v test_experiment.py
cd ..
.venv/bin/python CompositionalMVP/experiment.py \
  --output CompositionalMVP/results/my_pilot
.venv/bin/python CompositionalMVP/controls.py \
  CompositionalMVP/results/my_pilot
```

For the longer run with an oversized latent budget:

```sh
.venv/bin/python CompositionalMVP/experiment.py --worlds lorenz_cross \
  --methods cross quadratic mlp --steps 6000 --primitives 4 \
  --output CompositionalMVP/results/my_overcomplete_run
.venv/bin/python CompositionalMVP/controls.py \
  CompositionalMVP/results/my_overcomplete_run
```

The default pilot fits five methods, three seeds, three worlds, and 1,500
optimizer steps per fit: 45 small CPU fits. Each directory includes the config,
source hash, exact datasets/preprocessing, all checkpoints, per-run metrics and
training curves, aggregate JSON/CSV, a summary PNG, and baseline scores/table
after running `controls.py`. Source snapshots are retained with the saved runs.

## Next gates, rather than a large sweep

1. Check longer training for the square-free/full-quadratic/neural comparison
   when the short pilot has strong seed sensitivity. Do not select seeds by
   OOD scores or call the best seed the result.
2. If recovery remains unreliable, test the two mechanisms separately: known
   factors with learned restricted dynamics, then unknown factors with an
   algebraically identifiable static teacher. This distinguishes optimization,
   representation, and mechanism-learning failures.
3. Only after a reproducible positive signal, replace sensors with small
   rendered images of the same states. Keep known factors for evaluation only;
   use nuisance augmentation that preserves the relevant state. The existing
   `SIGReg/nonlinear_images.py` contains a small CNN and blob renderer to adapt.
   A teacher learned without factor labels would replace the present whitening
   proxy in a separate experiment.
4. Real-image data comes after that gate. Augmentation agreement alone cannot
   verify recovered physical dynamics or causal intervention effects, so retain
   held-out combination tests and a controlled simulator in the evaluation.

See [REPORT.md](../reports/REPORT.md) for measured pilot results and their limitations.

## Run the broader seven-world suite

```sh
.venv/bin/python CompositionalMVP/world_suite.py \
  --output CompositionalMVP/results/my_world_suite
.venv/bin/python CompositionalMVP/summarize_suite.py \
  CompositionalMVP/results/my_world_suite
```

The default is 126 CPU fits (seven worlds, two sensors, three decoders,
three independent paired replicates), each with 4,000 steps and a fixed
five-coordinate budget. The same command refuses to overwrite old results.
Each directory retains source snapshots, full configuration, exact data and
preprocessing, checkpoints, training curves, and evaluation. The summary adds
the complete numerical table, a flat CSV, and a comparison figure.

World definitions and simulators are in `worlds.py`; `world_suite.py` contains
the training/data/evaluation protocol. The new recovery metric fixes both
coordinate assignment and linear probe coefficients on training data, so its
ordinary R² values differ from the original pilot's squared-correlation score.
