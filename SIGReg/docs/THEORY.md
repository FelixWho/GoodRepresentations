# Theory and research status

**Current contribution:** [precision sampling](../PRECISION_SAMPLING.md) focuses
on the loss of spectral anti-collapse protection after random compression.
It supplies a sharp unrestricted-linear collapse theorem and a concrete
persistent-direction algorithm, with population convergence proofs for diagonal
encoders and, under a sufficient sampler-speed condition, unrestricted matrices.
The document distinguishes these results from established logdet and
Gaussian-sampling methods and from unproved finite-particle neural-network claims.

**Direct nonlinear extension:** [the nonlinear SIGReg theorem](../theory/NONLINEAR_SIGREG_COLLAPSE.md)
proves that conditional averaging over weaker factors improves the actual
expected finite-batch objective under an explicit inequality. It supplies
nonconstant global optima that omit those factors over a centered Lipschitz
function class, and a near-optimum prediction-risk bound with representation
noise. Its weight condition differs from the original linear dimension/batch
condition; it does not certify arbitrary fixed CNN architectures.

The original mathematical result concerns global minimizers of the expected
alignment–SIGReg objective over **all** linear encoder matrices. The
[formal theorem and proof](../theory/main.tex) gives a sufficient condition
under which every minimizer annihilates the less-correlated input group, while
a matched spectral objective has only full-rank minimizers in an overlapping
regime. This is a written proof audit, not proof-assistant verification.

**Nonlinear update, 2 November 2026:** the
[research directions](../THEORY_RESEARCH_DIRECTIONS.md) add separate
Gaussian-preserving folding and Hermite-feature counterexamples, quantitative
downstream-risk bounds, and candidate remedies. Their assumptions and proof
drafts are explicit; they do not extend the original theorem to arbitrary
neural networks or establish the novelty of a new training algorithm.

Read the [model guide](MODEL.md) first for the data-generating process and loss.
The [empirical report](../EMPIRICAL_REPORT.md) describes finite training runs;
those runs do not prove global convergence or exact rank loss.

The [metric guide](METRICS.md) distinguishes measured variances and composite
losses from the constants and inequalities below. Variance values here use
unit-variance inputs and squared representation units; they are not MSE or MAE.

## A concrete certified setting

Take $d=4096,r=2048,N=256,\rho_g=0.6,\rho_b=0.2,\lambda=0.05$.
Define $\alpha=r/d$, $\bar c=\alpha c_g+(1-\alpha)c_b$, and

$$
Q_4=\sum_\ell w_\ell t_\ell^4,\quad
H_N=(N-1)Q_4,\quad B_0=G_N(1),\quad
K=\frac{\bar c+\beta B_0}{c_g}.
$$

The sufficient collapse condition is

$$
d+2>\frac{2\beta H_NK}{\alpha(c_b-c_g)}.
$$

For this setting, its two sides are $4098>3191.407873950944$.
Every random-slice global minimizer therefore has rank at most 2048 and
annihilates the weaker group. The spectral full-rank condition is also satisfied:

$$
c_b+\beta G_N'(0)=-20.30284314567<0.
$$

Thus every spectral global minimizer has rank 4096. The encoder's trace and
operator norm are not constrained in either optimization.

The proof uses rotational invariance to compare spectra, an objective bound to
control total variance, and a spherical derivative bound to show that moving
variance from a weaker mode to a stronger mode improves the objective. It handles
repeated eigenvalues and establishes existence of minimizers.

The main empirical setting $d=128,N=32$ does **not** satisfy this conservative
sufficient condition: $130<387.9751$. The campaign separately includes
$d=128,N=8$, where both collapse and full-rank certificates hold. Failure of
a sufficient condition is not evidence that collapse cannot occur.

## Restricted asymptotic boundary

Within the family having one variance per factor group, the note proves a sharp
asymptotic boundary. If $N/d\to\kappa>0$, the weaker variance at restricted
global optima converges to

$$
s_b^\infty=\max\{0,1-\kappa_c/\kappa\},\qquad
\kappa_c=\frac{\alpha(c_b-c_g)}{2\beta C_{\mathrm{quad}}},\qquad
C_{\mathrm{quad}}=0.2411842341\ldots.
$$

For the default correlations, $\alpha=1/2$, and weight,
$\kappa_c=3.9388975963$. Mean variance converges to one as a consequence of
optimization, without a trace constraint. At $N/d=4$, the predicted limiting
weaker variance is 0.015276; numerical restricted optima decrease from 0.123501
at $d=64$ to 0.015576 at $d=32768$.

This boundary has not been proved for arbitrary matrices: it does not establish
that unrestricted optima have equal eigenvalues within each group. Constants
and convergence checks are saved in [audit.json](../results/audit.json).

## Finite batch correction

The expected finite-batch regularizer does not uniquely prefer an isotropic
standard Gaussian: $G_N'(1)>0$. At $N=256$, its isotropic optimum has
variance approximately 0.99220224. The proof and current implementation retain
this variance-dependent finite-batch contribution. The population discrepancy
and expected empirical statistic must be distinguished.

## Literature and open questions

The proof note records the source review and bibliography. Normalization was
checked against the [official minimal implementation](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md).
[KerJEPA](https://arxiv.org/html/2512.19605v2) studies the sliced-kernel
interpretation and integrated directions. [Shared Gaussianization](https://arxiv.org/html/2610.10299v1)
treats finite-batch bias and local alignment-price criteria.
[Ziyin et al.](https://arxiv.org/html/2210.00638v2) study spectral selection in
linear self-supervised learning landscapes. The original review covered VISReg
and λ-JEPA at abstract level only; the November 2 update reads the relevant
VISReg sections and expands the comparison to feature suppression, sufficient
dimension reduction, and nonlinear redundancy removal. These comparisons do
not establish novelty.

The [nonlinear/downstream study](../NONLINEAR_AND_DOWNSTREAM.md) now supplies
controlled-image CNN evidence and measured downstream prediction costs.
It does not prove global optimality or complete information loss in those CNNs.
The remaining theoretical questions include a sharp unrestricted phase boundary,
equal within-group eigenvalues, and practical nonlinear optimization guarantees.
The original theorem and restricted asymptotic result concern objective
preferences; they do not depend on poor optimization or missed directions.

## Reading and compiling the proof

The source is a standalone LaTeX article with its bibliography included. With a
local LaTeX installation, run from the repository root:

```bash
latexmk -pdf -cd SIGReg/theory/main.tex
```

Alternatively, run `pdflatex` twice from `SIGReg/theory/`. The Codex LaTeX editor
can also open and compile that folder. A TeX installation is optional for the
Python experiments.
