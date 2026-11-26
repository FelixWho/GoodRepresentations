# Experimental Handoff: Disentanglement Regularization Strength Sweep

## Objective

Determine whether increasing the weight of disentanglement regularization during JEPA training improves factor separation and downstream interaction prediction.

Our previous joint-training experiments did not establish a benefit over post-hoc recovery. However, we have not systematically tested regularization strength.

**Do not assume the current regularizers are ineffective until we test this.**

Reuse the existing repository, experimental infrastructure, and results. Focus on this question rather than rerunning the entire research campaign.

## 1. Regularizers to test

For encoder training, use

\[
L=L_{\mathrm{JEPA}}+\lambda L_{\mathrm{disentangle}}.
\]

Evaluate two existing methods:

- **D: Joint DSReg-like regularizer.** Use our differentiable Jacobian-based implementation. Explicitly distinguish it from the official frozen DSReg algorithm.
- **E: Joint higher-order regularizer.** Use our cubic-moment formulation, retaining its identifying-signal safeguards.

Compare against ordinary JEPA with post-hoc DSReg and post-hoc higher-order recovery.

## 2. Sweep regularization strength

Start with

\[
\lambda\in\{0,0.01,0.1,1,10,100\}.
\]

Because regularizer magnitudes may differ substantially, also measure the ratio of disentanglement-gradient norm to JEPA-gradient norm at a common checkpoint.

If the raw weight grid produces negligible or overwhelmingly dominant gradients, rescale it to cover meaningful relative strengths.

Do not use downstream labels to select weights.

Keep architectures, data, augmentations, representation dimensions, and encoder-training budgets matched across conditions.

## 3. Experiments

**A. Historical observation world**

Repeat the joint fine-tuning comparison from `JOINT_DISENTANGLEMENT_RESULTS_APPENDIX.md`, now varying regularizer strength.

Include post-hoc recovery baselines and evaluate both raw and optionally aligned joint embeddings.

**B. Original-observation interaction world**

Train fresh JEPA encoders using the observations from `SELF_SUPERVISED_REUSE_RESULTS_APPENDIX.md`.

The observed interaction graph should remain fixed, with the same five absent pairs reserved for downstream evaluation.

Do not reuse encoders trained on a different observation-generating mechanism.

This world is especially important because the previous experiment found:

- Oracle-factor unseen MSE: 0.0096
- JEPA + higher-order recovery: 0.785
- ICA without recovery: 0.254

Test whether stronger joint disentanglement closes this gap.

**C. Assumption-compatible controls**

Since the methods depend on different assumptions, include a small controlled world where each should work:

- Sparse dependency patterns for the DSReg-like penalty.
- Dense dependencies with identifiable cubic moments for the higher-order penalty.

This distinguishes inadequate weight from a mismatch between the regularizer and the data.

## 4. Metrics

For each weight, report:

| Metric | What it establishes |
|---|---|
| True-factor axis error | Whether disentanglement improved |
| Linear factor extraction error | Whether individual factors became accessible |
| Nonlinear factor extraction error | Whether information is recoverable nonlinearly |
| Pair-product reconstruction error | Whether interactions became accessible |
| Unseen-pair prediction MSE | Whether compositional usefulness improved |
| JEPA alignment and Gaussianity | Whether the original objective deteriorated |
| Identifying-signal magnitude | Whether the regularizer destroyed its own signal |

Use ground-truth factors only for evaluation, never encoder training or hyperparameter selection.

**Critical for Method E:** A smaller disentanglement loss is not sufficient. Verify on independent held-out data that the cubic identifying signal remains strong. Earlier runs failed this safeguard; do not treat their lower losses as successful disentanglement.

## 5. Execution

First run three matched seeds across the full weight sweep.

Plot three curves against log regularization strength:

1. Factor recovery error.
2. Unseen-interaction prediction MSE.
3. Identifying-signal strength.

Include the zero-weight and post-hoc baselines on the same plots.

Inspect whether stronger regularization actually improves factor recovery, whether it damages the JEPA objective, and whether improvements carry through to the interaction head.

If a valid configuration shows a meaningful improvement, select a small number of candidate weights using only unlabeled validation criteria. Then run approximately 20 independent seeds for confirmatory downstream comparison.

If all weights fail, report whether the failure is due to weak regularization, signal destruction, poor factor recovery, or loss of task-relevant information.

## 6. Deliverable

Create `DISENTANGLEMENT_WEIGHT_SWEEP_RESULTS.md` containing:

- Exact weights and measured gradient ratios.
- Factor error versus weight.
- Interaction error versus weight.
- Signal-preservation diagnostics.
- Comparison with post-hoc recovery.
- Paired uncertainty across seeds.
- A clear conclusion: **Was insufficient regularization strength the problem?**

Preserve checkpoints, configurations, and per-seed outputs.

**Most important:** We want to know whether increasing \(\lambda\) actually makes the factors more separated, and whether that translates into more accurate unseen-interaction prediction. Those are two separate questions.