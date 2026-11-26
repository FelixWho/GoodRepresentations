# Experimental Handoff — Controllable Interaction Complexity in JEPA

## 1. Research objective

We want to investigate:

**Can we encourage JEPA to expose interactions of limited order, and does this improve generalization to combinations of latent factors absent from labeled training?**

For example, a representation might expose individual factors and their pairwise interactions without explicitly exposing arbitrary three-way interactions.

We want a hyperparameter \(k\) governing the maximum interaction order accessible to a **linear downstream predictor**.

This is a research question about representation quality beyond disentanglement. Do not make factor recovery or comparison with DSReg the main contribution.

## 2. Existing work — reproduce, don't reinvent

First, inspect the supplied `jepa_order_experiment_handoff.zip`, especially:

- `PROTOCOL.md` — complete experimental specification.
- `config.template.json` — proposed configurations.
- `run_checks.py` — reproducible mathematical checks.
- `analysis/order_next/implementation/` — regularizer and pilot implementations.

The existing theory establishes a conditional relationship between forbidden higher-order interaction energy and generalization error.

A small pilot using exact Gaussian factors found:

| Method | Training-distribution MSE | Held-out-combination MSE |
|---|---:|---:|
| Unregularized head | 0.2874 | 0.7038 |
| Order-controlled head | 0.0005 | 0.0025 |
| Fixed pairwise features | 0 | 0 |

These are controlled checks, **not experiments on trained JEPA representations**.

Your job is to determine whether the mechanism survives realistic learned representations and whether learned interaction features provide anything beyond fixed features.

## 3. Experimental setup

### Generate five latent factors

Use independent standard Gaussian factors:

\[
Z=(Z_1,\ldots,Z_5)\sim\mathcal N(0,I_5).
\]

We need five factors because our positive theoretical result requires \(d>2k\), with \(k=2\).

The previous four-factor JEPA checkpoints cannot be used for the main test.

Extend the existing nonlinear synthetic renderer in `GoodRepresentations/Accessibility` to five factors. Preserve its paired-view construction and training conventions wherever appropriate.

### Hold out combinations from downstream labels

Define

\[
\chi(z)=\prod_{i=1}^5\operatorname{sign}(z_i).
\]

Split the latent space into:

- **Labeled training distribution:** \(\chi(z)=+1\).
- **Held-out test distribution:** \(\chi(z)=-1\).

The encoder may see unlabeled examples from the entire distribution during self-supervised pretraining.

Only downstream labels are restricted.

This distinction must be explicit. We are testing generalization to unseen **labeled combinations**, not combinations absent from all pretraining data.

Ground-truth factors may be used to construct the evaluation split and targets, but not for encoder training, factor recovery, head fitting, or hyperparameter selection.

## 4. The proposed regularizer

Start from a frozen representation \(U=f_\theta(X)\), optionally after our existing label-free factor recovery.

Learn an interaction head:

\[
H=h_\phi(U).
\]

The downstream representation is

\[
R(U)=[U,H].
\]

**Crucially, regularize the entire exposed representation, not just \(H\).**

Our earlier analysis found that a linear predictor can subtract a retained primitive from the head and expose a hidden higher-order interaction. A head-only penalty misses this bypass.

Use the supplied interaction contrast operator to construct

\[
Q_k=
2^{-(k+1)}
\sum_{|S|=k+1}
\mathbb E[\Delta_S R\,\Delta_S R^\top],
\]

where \(\Delta_S\) measures how the representation changes when coordinates in \(S\) are independently replaced.

Let \(\Sigma\) be the centered covariance of the complete representation under the declared Gaussian reference distribution.

Define

\[
\boxed{
\eta_k=
\lambda_{\max}
\left(\Sigma^{-1/2}Q_k\Sigma^{-1/2}\right).
}
\]

This measures forbidden higher-order structure accessible to a normalized linear readout.

For \(k=2\), we penalize interactions involving three or more factors.

Use the exact normalization and contrast conventions from `PROTOCOL.md`. Do not replace the operator-norm penalty with a trace penalty without identifying it as a different objective.

## 5. Experimental stages

### Stage 0 — Mathematical sanity checks (CPU)

Before training neural encoders:

1. Reproduce the five-factor example where maximum interaction orders 1, 2 and 3 give respective source/target errors \((1,1)\), \((0,0)\), and \((0,1)\).
2. Verify the four-factor failure boundary.
3. Verify the interaction contrast operator on known polynomial features.
4. Check the encoder-coordinate scrambling and retained-base cancellation counterexamples.
5. Verify that full polynomial-kernel predictions are invariant under orthogonal rotations.

These checks are mandatory. Stop and fix the implementation if they fail.

### Stage 1 — Fixed interaction features on learned JEPA representations

Train fresh five-factor JEPA encoders, then freeze them.

Compare the original and label-free recovered representations.

For each frozen representation, construct explicit interaction features. Use the provided Hermite feature dictionary, which distinguishes polynomial degree from the number of participating factors.

Compare:

- No interaction head.
- Fixed pairwise features.
- Fixed pairwise and three-way features.
- Matched-width features selected without an order penalty.
- Matched-width features selected with the order penalty.
- A hard order-two restriction.
- Random or balanced feature projections.
- A larger full pairwise expansion as a capacity reference.

Use **30 additional features** as the primary matched width and 10 as a secondary setting.

The fixed-feature spectral optimization is an established exact baseline in our protocol. Implement it before attempting a neural head.

**Primary question:** Does restricting interaction order improve held-out-combination prediction when the representation coordinates are imperfectly recovered?

### Stage 2 — Train a learned interaction head

Only proceed after Stage 1 establishes that the task is learnable from the recovered representation.

Use the architecture and optimization details supplied in `PROTOCOL.md`.

The proposed head is a tanh MLP:

\[
5\rightarrow64\rightarrow64\rightarrow m.
\]

Train with

\[
\mathcal L
=
\mathcal L_{\mathrm{alignment}}
+
\lambda\eta_2
+
\beta\mathcal L_{\mathrm{covariance}},
\]

where \(\beta=0.01\) in the proposed pilot configuration.

Use the supplied hyperparameter grid:

\[
\lambda\in\{0,0.01,0.1,1,10,100\}.
\]

Select checkpoints and regularization strengths using unlabeled validation criteria only.

The protocol specifies 5,000 optimization steps, batch sizes, contrast estimators, numerical safeguards and normalization procedures. Follow those settings unless a documented smoke-test failure necessitates a change.

**Primary question:** Does a learned, order-controlled interaction head outperform a strong fixed-feature head at the same representation width?

Importantly, the baselines must include fixed smooth features, not only Hermite polynomials. The protocol specifies both target-matched tanh pair features and a richer bounded-function dictionary.

### Stage 3 — Optional encoder adaptation

If Stages 1–2 are informative, investigate a constrained adapter on top of the frozen JEPA representation.

Do not immediately retrain the entire backbone with a freely changing latent coordinate system.

The interaction contrasts must remain anchored to fixed primitive coordinates; otherwise the encoder can hide high-order interactions inside individual coordinates.

Treat this as a separate experimental stage, not part of the initial result.

## 6. Downstream generalization tasks

Evaluate predictions on factor combinations with \(\chi(z)=-1\), using labels only from \(\chi(z)=+1\).

The primary task family is smooth pairwise interactions:

\[
y_{ij}
=
\frac{\tanh(2z_i)\tanh(2z_j)}
{\mathbb E[\tanh(2G)^2]},
\qquad G\sim\mathcal N(0,1).
\]

Also evaluate raw products \(z_i z_j\), higher-polynomial-degree but order-two interactions, and the exact sign-parity counterexample.

Use label budgets

\[
n\in\{32,128,512\}
\]

plus equally sized independent source-validation sets.

Use the **same downstream linear readout family, coefficient norm bound, data and label noise** across all representation methods.

Report both:

- Error on fresh samples from the labeled training distribution.
- Error on unseen labeled combinations.

A small gap is not enough if both errors are large.

## 7. What constitutes success?

We want to establish three claims, in increasing order of significance.

**Claim A — Order control works.**

The regularizer measurably reduces forbidden higher-order interactions in the complete representation.

**Claim B — Order control improves generalization.**

At comparable training-distribution prediction error, it reduces error on held-out combinations.

**Claim C — Learning the representation adds value.**

A learned interaction head provides an advantage over fixed pairwise and smooth interaction features with matched capacity and readout constraints.

Claim C is the most difficult. **Do not claim it if fixed features perform equally well or better.**

Also, improvements on pairwise targets must not be interpreted as universal benefits: the corresponding three-way target may require a different inductive bias.

## 8. Evaluation and statistical requirements

Begin with three smoke-test seeds. After freezing configurations, use 20 independent encoder/data seeds for the confirmatory experiment.

Report:

- Source-distribution MSE.
- Held-out-combination MSE.
- The source-to-target error gap.
- Measured interaction-order leakage.
- Primitive/factor recovery quality (evaluation only).
- Linear-readout coefficient norms.
- Covariance rank and conditioning.
- Compute cost and representation width.

Use paired confidence intervals across independent seeds. Do not count multiple factor-pair tasks or noise repetitions as independent seeds.

Prespecify a source-error noninferiority margin of 0.02 normalized MSE. Target improvement with substantially worse source fitting is not enough to support the intended transfer claim.

Never tune regularization strength, model architecture, or selected checkpoints using held-out-combination labels.

## 9. Required deliverables

Produce:

1. `ORDER_GENERALIZATION_RESULTS.md` — concise conclusions and primary comparisons.
2. Source-versus-held-out error plots.
3. Leakage-versus-generalization plots.
4. Fixed-feature versus learned-head comparisons.
5. Per-seed results, configs, fitted model checkpoints, numerical diagnostics and logs.
6. A reproducibility script and test suite.
7. A limitations section distinguishing population theory, synthetic checks, learned-JEPA evidence and untested claims.

Use the exact supplied protocol for implementation details rather than improvising unspecified choices.

**Final objective:** Determine whether controllable interaction order is a useful inductive bias for JEPA representations, and whether it produces a measurable generalization benefit beyond ordinary disentanglement and fixed interaction features.