# Experimental Handoff — Next Research Campaign

## Research objective

We want to establish whether **disentangled JEPA representations can learn reusable nonlinear interaction functions from self-supervised observations**, enabling new factor combinations to be learned with fewer labels.

Our recent reusable-interaction pilot found:

| Input representation | Unseen-pair MSE |
|---|---:|
| Oracle factors + shared-function head | 0.011 |
| Recovered JEPA + shared-function head | 0.341 |
| Raw JEPA + shared-function head | 0.578 |

These are exploratory three-seed results. The primary bottleneck appears to be representation quality, but we haven't isolated its cause.

Read the existing `REUSABLE_INTERACTIONS_RESULTS.md`, `VALIDATION_RESULTS.md`, and `ORDER_GENERALIZATION_RESULTS.md`. Reuse existing implementations, configurations, checkpoints, and evaluation infrastructure wherever applicable.

**Do not repeat earlier experiments unnecessarily.**

---

## Experiment 1 — Train JEPA with disentanglement regularization

**Priority: High | Requires encoder training**

### Hypothesis

Disentangling factors during JEPA pretraining produces better reusable-interaction features than disentangling a frozen encoder afterward.

### Methods

Compare these encoder-training strategies:

| Method | Encoder training | Post-processing |
|---|---|---|
| A | JEPA + SIGReg | None |
| B | JEPA + SIGReg | Post-hoc DSReg |
| C | JEPA + SIGReg | Post-hoc higher-order recovery |
| D | JEPA + SIGReg + DSReg | Optional final orthogonal alignment |
| E | JEPA + SIGReg + higher-order disentanglement penalty | Optional final orthogonal alignment |

After training, freeze every encoder and train the **same reusable shared-function interaction head**.

Important: our higher-order recovery method was originally formulated for frozen representations and orthogonal rotations. Directly applying its moment-diagonalization loss to an unrestricted encoder may allow the encoder to destroy the identifying signal.

Before scaling Method E, verify that the loss cannot be minimized by eliminating the relevant moments. Track both off-diagonal moment energy and identifying-signal strength.

If true joint optimization is not technically feasible, distinguish an alternating rotation/encoder method from genuine end-to-end regularization.

### Evaluation

Measure:

- Factor recovery error, using ground truth only for evaluation.
- Primitive linear accessibility and retained information.
- Pair-interaction reconstruction error.
- Unseen-pair downstream MSE.
- Gaussianity, covariance rank, and identifying-signal strength.

**Decisive question:** Does Method D or E outperform the corresponding post-hoc recovery method under matched conditions?

---

## Experiment 2 — Identify why imperfect factors hurt interaction learning

**Priority: High | Mostly controlled computation**

### Hypothesis

Different kinds of representation error have different effects on compositional usefulness.

Start from oracle factors and introduce controlled distortions.

| Distortion | What it tests |
|---|---|
| Orthogonal rotation | Coordinate mixing, no information loss |
| Smooth invertible nonlinear mixing | Information preserved, harder nonlinear extraction |
| Coordinatewise nonlinear transformations | Factor separation preserved, function shapes changed |
| Additive noise | Genuine information loss |
| Approximate factor recovery | Realistic errors from our existing method |

Vary distortion strength systematically.

Train the identical shared-function head on each representation. Evaluate the same unseen interaction targets.

Compare performance before and after applying available recovery algorithms.

### Main questions

1. Is recovery quality sufficient to explain the observed 0.011-to-0.341 degradation?
2. Are nonlinear distortions more damaging than rotations?
3. Can additional function capacity compensate for imperfect factors?
4. Do smooth, low-sensitivity scalar functions tolerate factor errors better?

Report interaction MSE against primitive recovery error and distortion strength.

**Success:** Identify which failure mechanism actually limits our architecture and whether disentanglement regularization is likely to address it.

---

## Experiment 3 — Put reusable interactions inside JEPA's original observations

**Priority: High | Requires a new synthetic world and encoder training**

This is the most important experiment for establishing relevance to JEPA.

### Problem with our previous setup

The existing pilot introduces auxiliary interaction-observation channels after the original encoders were pretrained.

Thus, the interaction head receives information that wasn't necessarily used by JEPA during pretraining.

### New setup

Create five independent latent factors and generate observations containing unknown reusable interactions.

For example, the observation mechanism includes

\[
a_1(z_1)a_2(z_2),\quad
a_2(z_2)a_3(z_3),\quad
a_3(z_3)a_4(z_4),\quad
a_4(z_4)a_5(z_5),\quad
a_5(z_5)a_1(z_1).
\]

The remaining five pair interactions are absent from the observation mechanisms.

The \(a_i\) are unknown nonlinear functions. Begin with smooth odd functions to preserve compatibility with our cubic-moment factor-recovery analysis.

Train JEPA directly on augmented views of these observations. Use static views; no temporal prediction, factor labels, masks, or interventions are required.

**Important controls:**

- Verify that nonlinear rendering does not accidentally introduce the held-out interaction edges into other observation channels.
- Remove any exposed linear latent block that would create a trivial preprocessing shortcut.
- Do not reuse checkpoints pretrained on a different observation-generating mechanism.
- Test an oracle-factor condition before expensive encoder training.

Then train the same shared-function interaction head and evaluate unseen pairs.

### Comparisons

Use raw JEPA, post-hoc disentangled JEPA, and jointly disentangled JEPA if Experiment 1 succeeds.

Include ICA and relevant observation-only baselines.

**Decisive question:** Can interactions learned from JEPA's actual self-supervised observations be reused for pairs entirely absent from the observation mechanism?

---

## Experiment 4 — Learned functions versus fixed interaction features

**Priority: High | Can reuse Experiment 3**

### Hypothesis

Learning reusable component functions from unlabeled observations provides an advantage over fixed feature dictionaries at the same representation budget.

Compare:

- Shared learned scalar functions.
- Fixed multiscale tanh features.
- Fixed spline features.
- Fixed Hermite/polynomial features.
- Random features.
- Non-shared learned pair functions.
- A generic observation-prediction head.
- Full fixed dictionary as a larger-capacity reference.

Match exposed feature width and downstream linear-readout budgets. Report parameter count and training cost separately.

Vary the actual unknown scalar functions across independent synthetic worlds, rather than using one fixed function family.

Also test worlds where different observed pairs use unrelated scalar functions.

**Decisive question:** Does sharing learned component functions provide a genuine advantage when the true nonlinear function family is unknown?

The full fixed dictionary may outperform compact methods with enough labels; report that rather than treating it as a failed baseline.

---

## Experiment 5 — Predictability versus compositional accessibility

**Priority: Medium | Independent theory/experimental track**

Our earlier theory suggests that maximizing cross-view predictability can favor representations with poor interaction accessibility.

### Experiment

Construct controlled paired-view worlds varying:

1. Individual-factor cross-view correlation.
2. Strength of nonlinear interactions.
3. Whether interactions have predictive structure beyond individual factors.

Compare encoder objectives:

- Standard JEPA alignment + SIGReg.
- JEPA with a learned predictor.
- Full logdet cross-view objective under comparable marginal regularization.

Keep representation width, training data, architecture, and evaluation conditions matched.

Measure both cross-view prediction and accessibility of individual factors, pair products, and reusable nonlinear interactions.

Control covariance and Gaussianity differences before attributing changes to the objective.

**Decisive question:** Can a better predictive objective consistently produce a less compositionally useful representation?

The Gaussian population examples already establish that this can happen in theory. This experiment tests whether the distinction matters for learned encoders.

---

## Execution plan

Run Experiments 1, 2, and 3 as independent workstreams.

Experiment 4 should reuse encoders and data from Experiment 3. Experiment 5 can run independently.

Use three-seed smoke tests first, then prespecified confirmatory runs with approximately 20 independent seeds or worlds where warranted.

For every comparison:

- Keep downstream task examples, labels, and noise paired.
- Use no true factors or held-out interaction targets for model selection.
- Report source/observed-pair and target/unseen-pair errors separately.
- Distinguish exact factor recovery, information preservation, and readout accessibility.
- Include strong fixed-feature baselines.
- Report paired confidence intervals at the independent seed/world level.
- Preserve unsuccessful runs and negative controls.

Do not automatically interpret reduced observation-reconstruction error as improved compositional generalization.

## Deliverables

Produce five concise reports:

- `JOINT_DISENTANGLEMENT_RESULTS.md`
- `FACTOR_DISTORTION_RESULTS.md`
- `SELF_SUPERVISED_REUSE_RESULTS.md`
- `LEARNED_VS_FIXED_RESULTS.md`
- `OBJECTIVE_ACCESSIBILITY_RESULTS.md`

Each report should include the primary result, relevant baselines, failure cases, statistical uncertainty, limitations, and references to raw reproducible outputs.

First provide a short status report after the smoke tests, identifying which experiments justify larger runs.

## What would constitute a real contribution?

The strongest result would demonstrate that:

1. JEPA learns useful individual factors.
2. Self-supervised observations identify reusable nonlinear functions of those factors.
3. The learned functions enable accurate prediction of interactions absent from the observation mechanisms.
4. This improvement survives imperfect learned factors and outperforms strong fixed-feature alternatives under a declared capacity and label budget.

We do not need all four to succeed to obtain an interesting research result.

If the experiments reveal that reusable functions are learnable only under identifiable observation mechanisms, or that poor factor recovery fundamentally limits composition, characterize that boundary precisely.

**Our overarching objective remains understanding what makes a representation useful—not merely assembling more regularizers.**