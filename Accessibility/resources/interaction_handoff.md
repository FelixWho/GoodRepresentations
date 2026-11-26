# Experimental Handoff: Learning Accessible Interactions in JEPA

## 1. Research objective

Our overarching goal is to understand what makes a learned representation useful beyond information preservation and disentanglement.

**Specific question:**

Can unlabeled paired observations help construct a compact representation of latent-factor interactions that offers better cross-view prediction while preserving access to individual interactions?

This is **not another factor-recovery experiment**. Assume factor recovery has already been performed, and hold the representation fixed.

We want to study how limited representation capacity should be allocated among interactions.

## 2. Prior results — already completed

Our theoretical investigation established:

1. Allowing interactions up to order \(k\) does not guarantee that an encoder allocates capacity across different interactions.
2. With \(M\) orthonormal interaction targets and \(m\) additional features, the average optimal linear prediction MSE is exactly \(1-m/M\).
3. Equal coverage minimizes the worst individual-interaction error.
4. Under diagonal Gaussian paired-view statistics, grouping similarly predictable interactions is optimal among equal-coverage linear heads.
5. When interaction cross-covariance is non-diagonal, using its full matrix can improve cross-view prediction without reducing individual-interaction accessibility.

The fifth result is our main experimental motivation.

In a toy model with four perfectly separated factors, six pair products, and three extra features, full-covariance grouping recovered the known optimal grouping in **20/20 seeds using 2,000 unlabeled pairs**.

This result already exists in the accompanying reproduction bundle. Do not spend substantial compute rediscovering it.

**What remains untested:** Whether this advantage persists on representations learned by an actual unsupervised JEPA encoder.

## 3. Main experiment: frozen learned JEPA representations

### Step 1 — Obtain the representations

Work in the existing `GoodRepresentations/Accessibility` repository.

Reuse saved paired-JEPA checkpoints from our twenty-seed nonlinear-world validation campaign.

Use the existing label-free recovery method to obtain a consistent recovered representation, if needed. Fix that representation for every subsequent head comparison.

Prefer the same 20 seeds (100–119) where compatible checkpoints and paired observations are available.

Do not:

- Retrain JEPA differently for different heads.
- Use ground-truth latent factors to recover axes.
- Use factor labels to choose the best checkpoint or coordinate subset.

If the existing saved representation is four-dimensional, keep all four coordinates. For other dimensions, choose the coordinate-selection rule before evaluating performance.

### Step 2 — Construct pairwise interactions

Let the frozen embedding be

\[
U=(U_1,\ldots,U_d).
\]

Construct the squarefree quadratic feature dictionary

\[
\psi(U)=(U_iU_j)_{i<j}.
\]

For \(d=4\), this gives six candidate interactions:

\[
\psi(U)=
(U_1U_2,U_1U_3,U_1U_4,
U_2U_3,U_2U_4,U_3U_4).
\]

Our additional representation has only three dimensions:

\[
\boxed{H=A\psi(U),\qquad A\in\mathbb R^{3\times6}.}
\]

Retain the original primitive embedding. The final representation is

\[
R(U)=[U,H].
\]

All methods must use the same original \(U\), interaction dictionary, and three-dimensional head budget.

Fit centering, standardization, and any head whitening on unlabeled fitting data only.

**Important:** The head is allowed to expose products directly to a linear readout. This differs from our previous experiments using quadratic downstream probes.

## 4. Compare the following head constructions

Implement these baselines:

| Method | Description |
|---|---|
| Base only | \(U\), without additional interaction features |
| Full expansion | All six products; larger-capacity reference |
| Top-three products | Select three products with highest estimated cross-view predictability |
| Random products | Select three products randomly |
| Random projection | Random rank-three linear projection of the six products |
| Random balanced grouping | Partition the six products into three pairs and average each pair |
| Sorted balanced grouping | Group products with similar estimated individual predictabilities |
| **Full-covariance grouping** | Select grouping using the entire paired-product cross-covariance matrix |

For balanced grouping, each head coordinate is the normalized sum of two products:

\[
H_j=\frac{\psi_a(U)+\psi_b(U)}{\sqrt2}.
\]

There are exactly **15 possible partitions** of six products into three unordered pairs. Enumerate all 15 for the full-covariance method.

Estimate the paired covariance

\[
K=\operatorname{Cov}(\psi(U^{(1)}),\psi(U^{(2)}))
\]

using unlabeled data.

For every grouping, construct the head, apply the same fitted normalization procedure, and evaluate its estimated optimized linear cross-view prediction score. Select the grouping with the highest score on unlabeled selection data.

In the exact orthonormal setting this score is

\[
\boxed{\|AKA^\top\|_F^2.}
\]

For learned, dependent features, use the appropriate fitted covariance inverses rather than blindly applying this simplified formula.

No factor labels or downstream prediction targets may influence grouping selection.

## 5. Evaluation: what constitutes a better representation?

### Primary metric A — Interaction accessibility

For every candidate product \(\psi_a(U)\), calculate the best linear prediction error from the final representation:

\[
\boxed{
E_a=\min_w\mathbb E[
(\psi_a(U)-w^\top R(U))^2].
}
\]

Use held-out data to estimate these errors.

Report:

- Error for each of the six products.
- Mean error across products.
- Maximum error (worst-accessible interaction).
- 90th-percentile error.

On the perfectly Gaussian, orthonormal control with three extra dimensions, the average error must equal \(0.5\). This is a mandatory sanity check.

**For learned representations, coefficient balancing does not guarantee equal accessibility.** Measure the actual errors, and compare prediction performance at matched empirical coverage where possible.

### Primary metric B — Cross-view prediction

Given paired views, evaluate how well the representation of one view linearly predicts the interaction head of the other.

Use an optimized linear predictor with its input and target stated explicitly.

Report held-out explained variance or MSE, with the normalization and prediction class fixed across methods.

**Our primary hypothesis is:**

Full-covariance grouping achieves better cross-view prediction than sorted or random grouping **without sacrificing individual-interaction accessibility**.

Separate prediction improvement from coverage changes. A method that improves prediction only by hiding certain products does not establish our intended result.

### Secondary metric — True latent interactions

After all heads have been fitted and frozen, use the simulator's ground-truth factors to construct evaluation targets:

\[
y=Z_iZ_j+\varepsilon.
\]

These labels are evaluation-only.

Measure how accurately each representation predicts true factor products through a linear readout.

This matters because products of *learned coordinates* may not equal products of *true factors*.

Optionally test labeled sample budgets

\[
n\in\{16,32,64,128,512\}
\]

with label noise variance \(0.1\).

Compare dense linear and one-coordinate linear readouts separately. Use identical examples, tasks, noise, and validation budgets across heads.

## 6. Experimental protocol

**Phase 1 — Verify the existing controls**

Extract `jepa_beyond_dsreg_reproduction.zip` and run:

```bash
python -m pip install -r requirements-checks.txt
python run_checks.py
```

Confirm the established diagonal-case optimality results and the 20-seed toy experiment.

Do not present these as new learned-JEPA results.

**Phase 2 — Smoke test**

Use two or three saved encoder seeds.

Verify that:

- The same frozen base is used across all methods.
- Normalization does not leak evaluation data.
- The head has exactly three additional dimensions.
- All six candidate products are evaluated.
- The full-covariance matrix is actually non-diagonal, beyond estimation noise.
- Whitening and regression are numerically stable.

If the interaction covariance is effectively diagonal, record that finding before proceeding.

**Phase 3 — Full evaluation**

Use 20 seeds if the smoke test succeeds.

For each seed, split unlabeled paired observations into separate head-normalization, method-selection, and held-out evaluation subsets.

Evaluate all baselines using identical paired samples and downstream tasks.

Report paired confidence intervals with the independent encoder/data seed as the statistical unit. Multiple tasks within a seed should be averaged before inference.

## 7. Essential safeguards

1. **No ground-truth factor labels during head construction.** They are only allowed for evaluation.
2. **Keep JEPA frozen.** We are isolating interaction-head quality, not comparing factor-recovery algorithms.
3. **Match capacity.** The full product expansion is a larger-capacity reference, not a fair three-dimensional competitor.
4. **Match coverage.** Better prediction at worse interaction access is a tradeoff, not an unconditional improvement.
5. **Avoid readout bypasses.** The primary predictor must be linear. An unrestricted nonlinear model with access to all primitives can construct the products itself.
6. **Separate readout classes.** Dense, one-coordinate, and nonlinear controls answer different questions.
7. **Report computational costs.** Compressing six products into three features does not automatically save the cost of constructing all six products.
8. **Do not claim compositional generalization.** These experiments test interaction accessibility and prediction on held-out IID samples.

## 8. What would constitute success?

The strongest positive outcome is:

**Using interaction relationships learned from unlabeled paired observations improves predictive performance at the same interaction-coverage budget on frozen JEPA representations.**

This would demonstrate that useful structure remains to be learned **even after the latent factors have been disentangled**.

A useful negative outcome is that sorted balanced grouping performs as well as full-covariance grouping. In that case, we have found a simple, inexpensive method that already captures the relevant tradeoff.

Do not introduce a complex neural interaction head merely to outperform a theoretically optimal baseline in its own model.

## 9. Required deliverables

Provide:

- A concise `INTERACTION_RESULTS.md` answering the primary hypothesis.
- One table comparing every method's held-out prediction score, mean product error, and worst product error.
- Prediction-versus-coverage plots.
- The empirical off-diagonal energy of the product cross-covariance, with uncertainty.
- Optional finite-label learning curves for true latent pair products.
- Raw per-seed results, code, configurations, and reproducibility instructions.
- A clear distinction between analytically established results, previous toy simulations, and genuinely new learned-JEPA experiments.

**Priority:** Complete the frozen-head experiment before attempting joint JEPA training or a new end-to-end regularizer.

The ultimate research goal is to determine whether interaction structure deserves explicit representation capacity beyond separated factors, and whether this structure can be learned using only self-supervised paired data.