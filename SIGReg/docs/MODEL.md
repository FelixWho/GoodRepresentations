# Model and terminology

The experiment asks whether an alignment objective combined with random-slice
Gaussian regularization preserves all factors shared between two views. We use
synthetic Gaussian data so that the shared factors and representation covariance
are known exactly. There are no images, labels, or pretrained networks.

[Overview](../../README.md) · [Empirical results](../EMPIRICAL_REPORT.md) · [Code map](../README.md)

For a plain-language definition of every number, axis, and error bar, see the
[metric guide](METRICS.md). In particular, retained variance is not a prediction
error, and the full objective is not MSE or MAE.

## Why collapse might be preferred

Alignment rewards two views producing similar representations. A factor that
varies more between views costs more to retain, even if it contains shared
information. Gaussian regularization opposes losing representation dimensions.
The research question is whether checking random one-dimensional projections
penalizes that loss strongly enough to outweigh the alignment benefit.

A concrete example illustrates the concern. A Gaussian with covariance
$2P$, where $P$ projects onto half the dimensions, has lost half its rank
but has the same total variance as the identity covariance. For a random unit
direction $a$, its projected variance $v_a=a^\top(2P)a$ satisfies

$$
\mathbb{E}[v_a]=1,\qquad
\mathbb{E}[(v_a-1)^2]=\frac{2}{d+2}.
$$

As dimension grows, typical projections look increasingly close to the target
variance despite the missing dimensions. This example motivates studying the
**complete alignment plus regularization objective**. It alone does not show
that training chooses a collapsed representation.

## Two views of each object

Draw an underlying object $S\sim\mathcal{N}(0,I_d)$. Its two views are

$$
X_i^{(v)}=\sqrt{\rho_i}S_i+\sqrt{1-\rho_i}\varepsilon_i^{(v)},
\qquad v\in\{1,2\},
$$

with independent standard Gaussian noises. Each view has covariance $I_d$,
and the correlation between the two views of factor $i$ is $\rho_i$.
The first $r$ factors have correlation $\rho_g$; the remaining $d-r$
have correlation $\rho_b$, with $0<\rho_b<\rho_g<1$.

Both groups contain shared signal. “Good” and “bad” in code identifiers mean
more and less correlated across views; they do not mean useful and useless.
The equal-correlation control sets $\rho_b=\rho_g$ to remove that distinction.

The encoder is $z=Wx$, with every entry of $W\in\mathbb{R}^{d\times d}$
trainable. There is no diagonal, fixed-trace, or rank constraint. Because the
input covariance is known, the population representation covariance is exactly
$\Sigma_Z=WW^\top$.

## The objective

Let $c_g=(1-\rho_g)/2$, $c_b=(1-\rho_b)/2$, and
$\beta=\lambda/(1-\lambda)$. The expected alignment loss is

$$
\mathcal{A}(W)=\frac{1}{4d}\mathbb{E}\|WX^{(1)}-WX^{(2)}\|^2
=\frac{1}{d}\left(c_g\sum_{i\le r}\|We_i\|^2+
 c_b\sum_{i>r}\|We_i\|^2\right).
$$

This is one quarter of the view-to-view MSE, averaged over objects and output
coordinates. It is not MSE against a label or a reconstructed input.

For a projected Gaussian of variance $v$, the expected finite-batch
Epps–Pulley statistic is

$$
G_N(v)=\sum_\ell w_\ell\left[
N\left(e^{-vt_\ell^2/2}-e^{-t_\ell^2/2}\right)^2
+1-e^{-vt_\ell^2}\right].
$$

Here $N$ is the number of independent objects per view. The implementation
uses 17 knots from 0 to 3 and Gaussian-weighted trapezoidal quadrature, as
specified in [the proof note](../theory/main.tex). SIGReg is computed separately
for each view and averaged; the two paired views are not pooled as independent
samples. The factor $N$ and finite-batch term in $G_N$ matter.

The random-slice objective is

$$
\mathcal{J}_{\mathrm{random}}(W)=\mathcal{A}(W)+
\beta\,\mathbb{E}_{a\sim\operatorname{Unif}(S^{d-1})}
G_N(a^\top WW^\top a).
$$

The reported losses divide the original weighted objective by $1-\lambda$.
This preserves the minimizers, but the numerical losses are in these rescaled
units. Expected finite-batch SIGReg is biased: its isotropic optimum need not
have variance exactly one. This differs from the population Gaussianity target.

## The matched spectral control

If $s_1,\ldots,s_d$ are the eigenvalues of $WW^\top$, the control uses

$$
\mathcal{J}_{\mathrm{spectral}}(W)=\mathcal{A}(W)+
\frac{\beta}{d}\sum_{j=1}^d G_N(s_j).
$$

It changes the projection directions while keeping the scalar statistic,
alignment loss, batch size, and regularization weight matched. Empirical
training samples covariance eigenvectors with replacement and detaches those
directions during differentiation. In this Gaussian model the omitted
contribution has zero expectation; the gradient identity is tested.

This is an oracle control using the known population covariance, not a proposed
minibatch covariance estimator. It isolates the role of the projection
geometry. When $N<d$, minibatch covariance is automatically rank-deficient;
all reported spectra instead use the population covariance.

## What is optimized and what is averaged

| Term | Meaning here |
|---|---|
| Unrestricted training | Optimize all entries of the dense matrix $W$ |
| Two-variance benchmark | Optimize one retained variance per group; a restricted family of encoders |
| Empirical training | Sample paired Gaussian views and fresh directions at each update |
| Analytic-batch training | Integrate out the data minibatch; random-slice training still samples fresh directions |
| Expected objective evaluation | Integrate out the minibatch; random-direction expectation is estimated with many fresh directions |
| Theoretical objective | Integrate out both minibatches and random directions |

`loss_mode="expected"` therefore does **not** mean an infinite number of
training directions. The spectral analytic-batch loss averages all eigenvalues.
The restricted random-slice benchmark uses deterministic beta quadrature.

## Metrics and parameter names

Variances and covariance eigenvalues are in squared representation units,
with input-factor variance normalized to 1. Ratios and fractions are
dimensionless. A lower loss means better fit to that specific objective;
larger variance or participation ratio is not automatically better downstream
performance. The [metric guide](METRICS.md) also maps saved JSON/CSV keys and
distinguishes seed SD, confidence intervals, and evaluation standard errors.

The per-group retained variances are

$$
V_g=\frac{1}{r}\sum_{i\le r}\|We_i\|^2,\qquad
V_b=\frac{1}{d-r}\sum_{i>r}\|We_i\|^2.
$$

A small $V_b/V_g$ indicates selective suppression of the weaker shared
factors. Participation ratio measures spectral concentration:

$$
r_{\mathrm{eff}}=\frac{(\operatorname{tr}\Sigma_Z)^2}
{\operatorname{tr}(\Sigma_Z^2)}.
$$

It is not algebraic rank or entropy-based RankMe. We also retain the full
spectrum and ranks at explicit relative eigenvalue thresholds. Small nonzero
singular values can still permit an exact noiseless inverse, so variance
suppression alone does not prove loss of all recoverable information.

| Mathematical quantity | Code or CLI name | Main experiment |
|---|---|---:|
| Dimension $d$ | `d`, `--d` | 128 |
| Stronger-group size $r$ | `r`, `--r` | 64 |
| Objects per view $N$ | `n`, `--batch-sizes` | 32 |
| Weight $\lambda$ | `lam`, `--lam` | 0.05 |
| View correlations $\rho_g,\rho_b$ | `rho_good`, `rho_bad` | 0.6, 0.2 |
| Per-group variance $V_g,V_b$ | `variance_good`, `variance_bad` | Measured after training |
| Ratio $V_b/V_g$ | `weak_to_good_ratio` | Measured after training |
| Participation ratio $r_{\mathrm{eff}}$ | `effective_rank` | Measured after training |

The main experiment group is named `anchor` in saved files. Its settings are
explicit in `empirical_campaign.py`; they differ from the single-run trainer's
defaults and from the larger theorem example. See the [results index](../results/README.md)
for other group names and data fields.
