# Experimental Handoff — Parallel Research Tracks

## Context

Our experiments have established the following:

**Experiment A:** With oracle factor coordinates, the shared-function head achieves unseen-interaction MSE 0.0106, versus 0.1726 for the best prespecified compact fixed-feature baseline, across 24 independent worlds.

**Experiment B:** With learned representations, performance deteriorates substantially. JEPA + DSReg achieves 0.8152, higher-order-recovered JEPA achieves 0.7294, and ICA achieves 0.6865. Even supervised nonlinear recovery achieves only 0.4325.

**Experiment C:** Our observation-coverage theory passes its population checks. Disconnected interaction graphs work, while isolating a factor causes a large deterioration in unseen-interaction prediction.

We now want to investigate several research directions **in parallel**. Each experiment should produce an independently interpretable result, including negative findings.

Reuse existing code, configurations, and checkpoints wherever possible. Do not repeat Experiments A–C unnecessarily.

---

## D1. Information Preservation and Factor Recoverability

**Research question:** Does the JEPA encoder discard information required for compositional prediction, or is that information present but difficult to recover?

### Experiment

Freeze the existing encoders from Experiment B.

Train supervised diagnostic decoders of increasing capacity to predict:

- Ground-truth latent factors \(Z_i\).
- Generating functions \(a_i(Z_i)\).
- Held-out interaction targets \(a_i(Z_i)a_j(Z_j)\).

Compare decoding from raw observations, raw JEPA embeddings, DSReg representations, higher-order-recovered JEPA representations, and ICA outputs.

Use linear regression, kernel ridge regression, and increasingly expressive neural decoders.

Evaluate learning curves as the amount of diagnostic supervision increases, including large-data approximation diagnostics.

### Key distinction

Factor recovery may be unnecessary if interaction targets remain predictable directly from the representation.

Estimate the best achievable downstream prediction error, approximating

\[
R^*(Y\mid U)
=
\mathbb E\left[
\left(Y-\mathbb E[Y\mid U]\right)^2
\right].
\]

This separates information accessibility from the limitations of particular decoder architectures.

### Deliverable

`INFORMATION_PRESERVATION_RESULTS.md`

Determine whether the evidence points toward information loss, nonlinear coordinate mixing, insufficient diagnostic decoder capacity, or an unnecessarily restrictive compositional head. Do not claim information loss solely because a finite-capacity decoder performs poorly.

---

## D2. Compositional Representations Without Disentanglement

**Research question:** Can we expose compositional interactions directly from entangled embeddings without recovering individual factors?

### Experiment

Our current head assumes factorwise coordinates:

\[
H(Z)=\left(q_i(Z_i)q_j(Z_j)\right)_{i<j}.
\]

Compare this approach against alternative feature maps operating directly on frozen representations \(U=F(X)\).

Include:

1. Full quadratic features, including squares:
   \[
   H_2(U)=\operatorname{vech}(UU^\top).
   \]
2. Polynomial features of degree at most two, including linear terms.
3. Low-rank quadratic projections learned from unlabeled observation prediction.
4. Compact shared nonlinear-function heads operating on learned projections of \(U\).
5. Our existing disentanglement-dependent head.

### Critical controlled test

First, start with known latent factors and apply an arbitrary invertible linear mixing \(U=AZ\).

The complete quadratic feature space should preserve quadratic expressivity under such mixing. Verify that its downstream accessibility remains unchanged, up to numerical error.

Then repeat with nonlinear mixing and with actual JEPA embeddings. Do not assume that quadratic features remain sufficient for nonlinear generating functions.

Compare both matched-width compact representations and larger-capacity feature maps, reporting the latter separately.

### Deliverable

`FACTOR_FREE_COMPOSITIONALITY_RESULTS.md`

Determine whether exact disentanglement is necessary for our desired downstream accessibility.

**This experiment could motivate a theorem that eliminates factor recovery altogether.**

---

## D3. Multi-Function Compositionality and Coverage

**Research question:** Does our multi-function theorem describe useful behavior beyond the single-function worlds tested so far?

### Experiment

Use oracle factor coordinates initially, but substantially generalize the observation mechanism:

\[
m(Z)=
\sum_{\{i,j\}\in E}
a_i(Z_i)^\top B_{ij}a_j(Z_j).
\]

Vary the number of reusable functions per factor:

\[
r\in\{1,2,3\}.
\]

Use several unrelated function families, including Fourier, spline, rational, and randomly generated smooth functions.

Vary the observation-coverage matrices

\[
G_i=\sum_{j,c} B_{ij,c}^{(i)}
B_{ij,c}^{(i)\top}.
\]

Compare:

- Full-rank, well-conditioned coverage.
- Full-rank but poorly conditioned coverage.
- Rank-deficient coverage.
- Disconnected interaction graphs.
- Approximate rather than exact sharing of functions.

Crucially, test whether degradation tracks the smallest eigenvalue

\[
\gamma_i=\lambda_{\min}(G_i).
\]

Train the correct-capacity multi-function head using observation targets, without supplying true functions, interaction coefficients, or graph edges.

Include flexible fixed-feature and non-shared-head baselines.

### Deliverable

`MULTIFUNCTION_COMPOSITIONALITY_RESULTS.md`

Evaluate whether observation coverage predicts recovery of reusable **function spaces**, not merely one function per factor.

Also test whether approximate function sharing produces gradual degradation rather than abrupt failure.

---

## D4. Established Image Datasets

**Research question:** Can our compositional approach improve downstream accessibility on observations not generated specifically for our method?

### Datasets

Start with:

- Shapes3D.
- SmallNORB.
- MPI3D-Sim and MPI3D-Real.

Run a small proof of concept on Shapes3D before scaling to real photographs.

### Experiment

Train LeJEPA representations from images without using factor annotations. Evaluate our existing shared-function head and factor-free alternatives against:

- Raw JEPA.
- JEPA + DSReg.
- Fixed nonlinear feature banks.
- Generic neural heads.
- Kernel and polynomial features.

Use the known factors only to define held-out evaluation tasks, assess factor recovery, and construct benchmark splits.

Evaluate two distinct capabilities:

**Interaction accessibility:** Can a low-label linear probe recover nonlinear functions involving two or more known factors?

**Combinatorial generalization:** How does performance change on held-out combinations of factor values?

Use identical training and evaluation splits across methods.

Do not equate withheld image combinations with interactions absent from the data-generating mechanism. These are different generalization questions.

### Deliverable

`REAL_DATA_COMPOSITIONALITY_RESULTS.md`

Report both positive and negative findings, with particular attention to whether our head improves over flexible nonlinear baselines at equal representation width and downstream label budget.

---

## D5. Kernelized Reusable Functions

**Research question:** Can kernel methods provide more expressive compositional functions without sacrificing compact downstream representations?

### Experiment

Replace each scalar learned function with a finite RKHS expansion:

\[
q_i(z_i)=
\sum_{m=1}^{M}\alpha_{im}k_i(z_i,c_{im}).
\]

Use Gaussian RBF and Matérn kernels, with centers selected from unlabeled training data.

Train coefficients from observation-prediction loss, preserving the existing shared-function structure.

Compare:

1. Original neural shared-function head.
2. Original fixed-dictionary shared-moments head.
3. Learned kernel-function head.
4. Fixed random kernel features.
5. Full kernel ridge regression as a larger-capacity reference.

Start with oracle factors, then apply the same heads to frozen learned representations from Experiment B.

Measure unseen-interaction MSE, representation width, approximation error, computational cost, and downstream label efficiency.

### Deliverable

`KERNEL_COMPOSITIONALITY_RESULTS.md`

Determine whether kernelized learning improves approximation or robustness over our existing function heads.

Do not treat standard RKHS universality as a new result. The interesting outcome would be learning compact reusable function banks from unlabeled observations.

---

## Common Experimental Requirements

For all five tracks:

- Preserve training, validation, and test separation.
- No factor labels or downstream labels during self-supervised representation fitting.
- Supervised recovery is permitted only in explicitly marked diagnostic experiments.
- Compare at matched representation widths, and separately report high-capacity baselines.
- Use common paired random seeds, noise realizations, and downstream evaluation splits wherever appropriate.
- Evaluate downstream training-label budgets of 16, 32, 64, 128, and 512, with equal validation-label budgets.
- Run implementation smoke tests before independent confirmation experiments.
- Prespecify primary comparisons for confirmatory runs.
- Report world-level confidence intervals and retain negative findings.

Avoid modifying algorithms to fit individual worlds after observing their results. Separate exploratory modifications from confirmatory tests.

## Final Research Synthesis

After the parallel experiments complete, produce:

`COMPOSITIONALITY_RESEARCH_SYNTHESIS.md`

Answer five questions:

1. Does JEPA preserve the information required for unseen compositional interactions?
2. Can we obtain compositionally accessible features without fully disentangled factors?
3. Does the multi-function observation-coverage theorem predict empirical behavior?
4. Does the approach generalize to established image datasets?
5. Does learning kernel functions improve expressivity or label efficiency?

Prioritize conclusions that suggest meaningful theoretical contributions rather than simply improving benchmark scores.

**The main objective is to discover the weakest structural assumptions under which self-supervised learning can produce reusable, compositionally accessible representations.**