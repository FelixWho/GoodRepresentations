# Experimental Handoff — Direction 1 (B + C)

## Research objective

We are investigating two connected questions:

**B. Interaction accessibility:** Does separating latent factors in a JEPA representation reduce the amount of labeled data needed to learn interactions between those factors?

**C. Higher-order recovery:** Can third-order statistical information recover individual latent factors in settings where DSReg's first-order dependency sparsity assumptions fail?

We already have promising results. Your task is to **validate, stress-test, and establish the limits of these findings**, rather than inventing another algorithm.

Work within the existing `GoodRepresentations/Accessibility` repository. Read `REPORT.md`, `FOLLOWUP.md`, `NONLINEAR_RESULTS.md`, and the existing protocols before changing experiments.

## 1. Current results to build upon

Our latest nonlinear-world experiment reported:

| Method | Interaction prediction MSE |
|---|---:|
| JEPA without recovery | 0.704 |
| JEPA + third-order recovery | **0.153** |
| ICA + Gaussianization + recovery | 0.309 |
| Shuffled-pair JEPA + recovery | 0.962 |

These results used three independent encoder seeds.

JEPA beat ICA in all three seeds, but the paired 95% confidence interval included zero. We therefore cannot yet claim superiority over ICA.

Separately, our method beat DSReg when observation dependencies were dense and cubic identifying signals were present. DSReg performed much better when its sparse-dependency assumptions held.

All experiments so far used synthetic data. None demonstrated compositional generalization to unseen combinations.

## 2. Experiment A — Establish reliability

Reproduce the latest nonlinear-world experiment with **at least 12 independent seeds**, preferably 20 if affordable.

Keep the existing nonlinear generative model, which eliminates the earlier linear-PCA shortcut.

Compare:

- Paired JEPA + our higher-order recovery.
- Paired JEPA without recovery.
- ICA + marginal Gaussianization + the same recovery.
- Shuffled-pair JEPA + recovery.
- At least one competitive multiview method, preferably Deep CCA, with a comparable encoder capacity and training budget.

Use the same observation samples, training budgets, recovery samples, and downstream tasks whenever a paired comparison is possible.

**Primary questions:**

- Does JEPA consistently beat ICA after recovery?
- Does recovery consistently improve JEPA?
- Is the advantage attributable to paired-view learning rather than marginal Gaussianity?

Report paired confidence intervals over independent encoder/data seeds. Do not count multiple downstream tasks on the same encoder as independent experimental replicates.

## 3. Experiment B — Remove the manually selected cubic anchor

Our current method uses a designated scalar observation containing information that identifies latent factors through third-order moments.

This is a substantial assumption.

Develop a **label-free anchor selection procedure**:

1. Generate candidate scalar projections of the observed data, such as \(t=a^\top X\).
2. Estimate their third-order identifying signal using the existing cross-fitted moment estimator.
3. Select informative projections using only unlabeled training/validation data.
4. Apply the existing residualization and joint-diagonalization recovery method.

Do not select anchors using ground-truth factor recovery error.

Compare oracle-designated anchors, automatically selected anchors, and random anchors.

Vary signal strength and add fixed observation noise to determine when automatic recovery succeeds or fails.

If no informative anchor exists, report that failure. Do not automatically assume every observation has usable third-order structure.

**Success condition:** Automatic anchor selection retains a meaningful fraction of the recovery advantage without using ground-truth factor labels.

## 4. Experiment C — Fair comparison with DSReg

We want to characterize complementary regimes, not demonstrate that one method universally dominates.

Construct controlled worlds varying two independent properties:

| Property | Settings |
|---|---|
| First-order dependency footprints | Distinct/sparse versus identical/dense |
| Third-order identifying signal | Present versus absent |

This gives four settings.

For each setting, compare:

- No recovery.
- DSReg with the existing validated implementation.
- Raw third-order moment recovery.
- Cross-fitted residualized joint-moment recovery.
- Automatically selected-anchor recovery, if Experiment B succeeds.
- Evaluation-only oracle rotation.

Give DSReg a reasonable optimization budget, including its previously tested larger setting. Document its objective, Jacobian estimation, restarts, convergence, and held-out sparsity loss.

Control the total number of unlabeled samples available to each method and distinguish structural failures from numerical estimation errors.

**Success condition:** Characterize which assumptions predict the success of each method. DSReg should remain a strong baseline in worlds satisfying its assumptions.

## 5. Experiment D — Test downstream interaction accessibility

This is the connection to representation quality.

After pretraining and recovery, freeze every representation.

Generate fresh supervised tasks of the form

\[
y=Z_iZ_j+\varepsilon,
\qquad \varepsilon\sim\mathcal N(0,1),
\]

where the interacting pair is unknown to the downstream learner.

Use matched data and randomly chosen factor pairs across representations.

Evaluate multiple training-label budgets, for example:

\[
n\in\{16,32,48,96,192,384\}.
\]

Keep validation and test sets independent.

Compare readouts:

- One-term quadratic predictor (selects one coordinate product).
- Sparse quadratic predictor allowing several terms.
- Dense quadratic ridge predictor.
- A bilinear predictor as a control.

Measure excess MSE against the noiseless target, excluding irreducible label noise.

**We specifically want to see whether recovery helps sparse predictors more than dense predictors.** An orthogonal rotation should not improve an exactly rotation-equivariant dense quadratic learner merely by changing its coordinates.

Also report pair-product reconstruction error and evaluation-only factor-axis recovery error, so we can distinguish poor recovery from poor downstream fitting.

## 6. Essential safeguards

- Ground-truth factors may generate synthetic evaluation labels and measure recovery accuracy. They must **not** be used to train encoders, recover axes, choose anchors, or select hyperparameters.
- Training, recovery, validation, and final evaluation data must be disjoint as appropriate.
- Keep the same samples, labels, noise, and downstream tasks across paired comparisons.
- Preserve unsuccessful methods and seeds. Do not select runs based on test-set performance.
- Include observation-only baselines. Do not reintroduce the exposed full-rank linear observation block from the original benchmark.
- Measure how close learned representations are to an orthogonal transformation of the true factors, using ground truth for **evaluation only**. This is an important assumption of our recovery theory.
- Do not interpret lower IID interaction prediction error as evidence of unseen-combination generalization.

## 7. Deliverables

Provide:

1. **A concise results report** with the central tables, paired confidence intervals, and conclusions.
2. **Learning curves** plotting interaction prediction error against labeled sample count.
3. **Recovery comparisons** across the four DSReg/third-order structural regimes.
4. **Automatic anchor-selection results**, including signal/noise failures.
5. **Raw per-seed results, configs, scripts, checkpoints, and logs**, sufficient to reproduce the reported numbers.
6. **A limitations section** explicitly separating demonstrated improvements from untested assumptions.

Avoid a large, unfocused training sweep. Prioritize Experiment A first, then automatic anchor selection and structural comparisons, followed by downstream label-efficiency curves.

## 8. What would constitute a useful research result?

We do **not** need to demonstrate that our method is better than DSReg everywhere.

A valuable result would establish that:

- Higher-order information enables factor recovery under assumptions different from DSReg's.
- The recovery method works on learned JEPA embeddings without factor labels or manually designated observation anchors.
- Recovered factor structure substantially improves interaction learning for restricted, sparse readouts.
- We can predict when these improvements occur and when they fail.

The broader goal is to understand **what properties make a representation useful**, particularly whether exposing reusable latent variables makes learning their interactions more efficient.

Do not develop an interaction-order regularizer in this experimental assignment. That remains a separate theoretical direction.