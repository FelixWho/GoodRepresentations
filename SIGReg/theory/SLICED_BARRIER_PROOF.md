# Random slicing can remove a spectral barrier against collapse

**Research derivation, 2 November 2026.** This note proves a sharp collapse
boundary for an idealized alignment-plus-sliced-log-determinant objective.
It does not assert that the trained models reported in another paper collapse,
and it does not establish novelty over all prior work.

The central distinction is simple: **a random low-dimensional view of a
rank-deficient cloud can still have full rank.** A log-determinant barrier
applied inside that view therefore need not be a barrier against losing
dimensions in the original cloud.

This matters for [lambda-JEPA, Appendix B.1](https://arxiv.org/html/2609.35288v2#A2.SS1).
That appendix proves that the expected sliced regularizer has the same unique
preferred mean and covariance as its full-covariance counterpart. Its
implementation uses random subspaces because a minibatch covariance can be
singular in the full representation dimension. The results below distinguish
the preferred covariance of the regularizer alone from the minimizer of the
complete objective, and distinguish a full-covariance barrier from its sliced
implementation. The analysis uses the favorable case of zero numerical
stabilization, before adding the practical complications of stale buffers or
optimization.

## 1. Setup

Let $d$ be the representation and input dimension, let $1\le r<d$, and write
$P_r=\mathrm{diag}(I_r,0)$ and $\alpha=r/d$. Two centered Gaussian views have
individual covariance $I_d$ and diagonal cross-view covariance, with stronger
correlation $\rho_g$ in the first $r$ input coordinates and weaker correlation
$\rho_b$ in the others. Assume $0<\rho_b<\rho_g<1$ and define

$$
c_g=\frac{1-\rho_g}{2},\qquad
c_b=\frac{1-\rho_b}{2},\qquad
C=c_gP_r+c_b(I_d-P_r).
$$

The encoder is any matrix $W\in\mathbb R^{d\times d}$. There is no imposed
rank or trace constraint. The repository's alignment loss is

$$
A(W)=\frac{1}{4d}\mathbb E\|WX^{(1)}-WX^{(2)}\|^2
=\frac1d\mathrm{tr}(WCW^\top).
$$

For an integer slice width $1\le k\le d$, let $Q\in\mathbb R^{d\times k}$
be Haar-uniform among orthonormal frames, meaning $Q^\top Q=I_k$.
For a zero-mean representation with covariance $\Sigma$, define

$$
\mathcal R_k(\Sigma)
=\frac1{2k}\mathbb E_Q\left[
\mathrm{tr}(Q^\top\Sigma Q)-k-\log\det(Q^\top\Sigma Q)
\right].
$$

The full objective is

$$
J(W)=A(W)+\beta\mathcal R_k(WW^\top),\qquad \beta>0.
$$

This is the zero-mean, equal trace/log-determinant-weight population
specialization of the sliced spectral penalty. A singular projected covariance
has infinite penalty. All logarithms are natural.

For the theorem, $c_g,c_b$ may more generally be any constants satisfying
$0<c_g<c_b$. This permits the view-center transformation in Section 7.

## 2. Exact penalty of a collapsed covariance

For any scale $s>0$ and any rank $r\ge k$,

$$
\boxed{
\mathbb E_Q\log\det(Q^\top sP_rQ)
=k\log s+
\sum_{i=1}^{k}\left[
\psi\left(\frac{r-i+1}{2}\right)
-\psi\left(\frac{d-i+1}{2}\right)
\right],}
$$

where $\psi$ is the digamma function. In particular, the expectation is
finite even when $r<d$.

To prove the identity, draw a $d\times k$ matrix $G$ with independent standard
Gaussian entries and use $Q=G(G^\top G)^{-1/2}$. Its column frame is Haar.
If $G_r$ denotes its first $r$ rows, then

$$
\det(Q^\top P_rQ)=\frac{\det(G_r^\top G_r)}{\det(G^\top G)}.
$$

For an $n\times k$ standard Gaussian matrix, successive Gram-Schmidt residual
lengths have squared lengths distributed as chi-squared variables with
$n,n-1,\ldots,n-k+1$ degrees of freedom. Their product is the Gram determinant.
The standard gamma integral gives
$\mathbb E\log\chi^2_\nu=\psi(\nu/2)+\log2$ for $\nu>0$.
Taking the difference of the two expected log determinants proves the formula;
independence of the numerator and denominator is not needed.

Also,

$$
\mathbb E_Q\mathrm{tr}(Q^\top sP_rQ)=\frac{ksr}{d}.
$$

If $r<k$, every projected covariance is singular and the penalty is infinite.
Thus the strict infinite barrier from random width-$k$ slices excludes ranks
below $k$; it does not exclude ranks between $k$ and $d-1$.

### Trace-preserving collapse can have a small penalty

Set $s=d/r$, so that the rank-$r$ covariance has the same total variance as
$I_d$. Its exact penalty is

$$
\mathcal R_k\left(\frac drP_r\right)
=\frac12\log\frac rd
+\frac1{2k}\sum_{i=1}^{k}\left[
\psi\left(\frac{d-i+1}{2}\right)
-\psi\left(\frac{r-i+1}{2}\right)
\right].
$$

For fixed $k$, with $r/d\to\alpha\in(0,1)$,

$$
\boxed{
\mathcal R_k\left(\frac drP_r\right)
=\frac{k+1}{4}\left(\frac1r-\frac1d\right)+O(d^{-2}).}
$$

This follows by substituting
$\psi((n-i+1)/2)=\log(n/2)-i/n+O(n^{-2})$ for each fixed $i$.
The penalty tends to zero while a fixed fraction of dimensions is absent.
This asymptotic statement assumes fixed slice width; it does not assert a
vanishing penalty when $k$ is a fixed positive fraction of $d$.

For comparison, the full penalty has
$\mathcal R_d((d/r)P_r)=+\infty$ whenever $r<d$.

## 3. A sharp theorem for the complete objective

**Theorem.** Under the assumptions in Section 1, the objective has a global
minimum. Its input Gram matrix $M=W^\top W$ is unique across all global
minimizers and has the form

$$
M_\star=s_gP_r+s_b(I_d-P_r),\qquad s_g\ge s_b\ge0,\qquad s_g>0.
$$

Every global minimizer annihilates the entire weaker input group if and only if

$$
\boxed{r(c_b-c_g)\ge(k+1)(c_b+\beta/2).}
$$

When this condition holds,

$$
\boxed{s_b=0,\qquad
s_g=\frac{\beta}{\alpha(2c_g+\beta)}.}
$$

The non-strict inequality includes equality: the optimum is still the unique
rank-$r$ Gram matrix at the boundary. If the inequality fails, then $s_b>0$
and every optimal $W$ is full rank. In particular, the collapsed solution is
impossible when $r\le k+1$.

This is an unrestricted linear-encoder theorem, not an optimization restricted
in advance to two variances. The two-variance form follows from uniqueness and
the symmetries of the objective.

### Proof: rewrite the problem as a convex covariance problem

The matrices $WW^\top$ and $M=W^\top W$ have the same eigenvalues.
Haar invariance makes their expected sliced penalties identical, and every
positive semidefinite $M$ has a factorization $W^\top W=M$. Therefore the
optimization is exactly equivalent to minimizing

$$
\mathcal J(M)
=\frac1d\mathrm{tr}\left[(C+\tfrac\beta2 I_d)M\right]
-\frac\beta2
-\frac\beta{2k}\mathbb E_Q\log\det(Q^\top M Q)
$$

over $M\succeq0$.

The finite domain is precisely the positive semidefinite matrices of rank at
least $k$. Finiteness follows from Section 2 and upper/lower comparisons with
the positive eigenvalues of $M$ on its support. This domain is convex: a
positive convex combination of two positive semidefinite matrices has kernel
equal to the intersection of their kernels.

For each frame, negative log determinant is convex. It is strictly convex
between two distinct projected positive definite matrices. If $M\ne N$, a
positive-measure set of frames has $Q^\top M Q\ne Q^\top N Q$: choose a
unit vector with nonzero quadratic form under $M-N$, include it in a frame,
and use continuity and full support of Haar measure. Consequently the expected
negative log determinant is strictly convex on its finite domain.

Existence follows as well. The sliced regularizer is nonnegative, so
$\mathcal J(M)\ge c_g\,\mathrm{tr}(M)/d$. A finite sublevel set is bounded.
The nonnegative per-frame penalties are lower semicontinuous on positive
semidefinite matrices; Fatou's lemma gives lower semicontinuity after taking
the expectation. The identity is feasible with finite loss, so a compact
sublevel set contains a minimizer. Strict convexity makes it unique.

### Proof: symmetry forces equal variances within each group

Conjugation by any orthogonal matrix acting separately within the stronger
and weaker groups leaves $C$ and $\mathcal J$ unchanged. Uniqueness forces
$M_\star$ to be invariant under every such conjugation, which gives the stated
block-scalar form. If $s_g<s_b$, swapping one stronger and one weaker coordinate
leaves the spectral penalty unchanged and strictly decreases the alignment
term. Thus $s_g\ge s_b$, and $s_g>0$ because the zero matrix is infeasible.

### Proof: the exact derivative at a collapsed boundary

Write

$$
H=Q^\top P_rQ,\qquad I_k-H=Q^\top(I_d-P_r)Q.
$$

At a candidate boundary $s_b=0$, the projected covariance is $s_gH$.
When $r\ge k$, minimizing over the positive scale $s_g$ yields

$$
\frac{\partial\mathcal J}{\partial s_g}
=\alpha(c_g+\beta/2)-\frac\beta{2s_g}=0,
$$

and therefore $s_g=\beta/[\alpha(2c_g+\beta)]$.

For $r>k+1$, the required inverse moment is

$$
\boxed{\mathbb E_Q\mathrm{tr}\big[H^{-1}(I_k-H)\big]
=\frac{k(d-r)}{r-k-1}.}
$$

For completeness, split $G$ into its first $r$ and remaining $d-r$ rows and
write $W_r=G_r^\top G_r$, $W_b=G_b^\top G_b$. Trace invariance gives
$\mathrm{tr}[H^{-1}(I_k-H)]=\mathrm{tr}(W_r^{-1}W_b)$.
The two Gram matrices are independent and $\mathbb E W_b=(d-r)I_k$.
The diagonal entries of $W_r^{-1}$ are reciprocals of squared residual
lengths after regressing one Gaussian column onto the other $k-1$ columns.
Those residuals have $r-k+1$ degrees of freedom. Since
$\mathbb E[1/\chi^2_\nu]=1/(\nu-2)$ for $\nu>2$, and sign symmetry makes
the expected off-diagonal entries zero,
$\mathbb E W_r^{-1}=I_k/(r-k-1)$. This proves the inverse-moment identity.

The right derivative in the weak variance at its boundary-optimal scale is

$$
\begin{aligned}
\left.\frac{\partial\mathcal J}{\partial s_b}\right|_{s_b=0+}
&=(1-\alpha)(c_b+\beta/2)
-\frac{\beta(d-r)}{2s_g(r-k-1)}\\
&=\frac{d-r}{d}\left[
c_b+\beta/2-\frac{r(c_g+\beta/2)}{r-k-1}
\right].
\end{aligned}
$$

Convexity makes this derivative being nonnegative necessary and sufficient
for the boundary point to minimize the two-variance problem. Rearranging gives
the theorem's inequality. Since the unique unrestricted minimizer lies in
this two-variance family, it is also necessary and sufficient for unrestricted
collapse. Strict convexity settles the equality case.

If $r<k$, the boundary has infinite penalty. If $r=k$ or $r=k+1$, the inverse
moment diverges and the weak right derivative is negative infinity. To see
that differentiation still gives the correct one-sided conclusion, apply
monotone convergence to the nonnegative right difference quotients of
$\log\det(s_gH+s_b(I_k-H))$ as $s_b$ decreases to zero. In these cases a
small positive weak variance always improves the objective. Finally, the
theorem's collapse inequality itself implies $r>k+1$, since
$c_b-c_g<c_b+\beta/2$.

For any optimal matrix $W$ and any weaker input vector $u$, the collapsed Gram
matrix satisfies $\|Wu\|^2=u^\top M_\star u=0$. Thus the conclusion is actual
annihilation of that input group, not merely small covariance eigenvalues.

## 4. Consequence for downstream information

In the latent Gaussian model used in this repository,

$$
X_i^{(v)}=\sqrt{\rho_i}S_i+\sqrt{1-\rho_i}\,\varepsilon_i^{(v)},
$$

all factors and noises are independent standard Gaussians. Exact annihilation
of the weaker coordinates makes $S_i$ independent of $WX$ for every weaker
factor. Consequently its optimal prediction MSE is $1$, compared with
$1-\rho_b$ from the original input. This is a statement about ideal decoders
and exact global minima, not a claim about a finite trained probe.

## 5. Concrete certified settings

All values use $\beta=1/19$, corresponding to nominal weight $0.05$ under the
repository's objective normalization. The table compares the two sides of
the sharp collapse inequality; it does not report prediction MSE.

| Setting | $d$ | $r$ | $k$ | $c_g$ | $c_b$ | $r(c_b-c_g)$ | $(k+1)(c_b+\beta/2)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original correlation gap, narrow blocks | 4,096 | 2,048 | 128 | 0.20 | 0.40 | 409.6000 | 54.9947 |
| One-third-width blocks, larger correlation gap | 384 | 192 | 128 | 0.05 | 0.45 | 76.8000 | 61.4447 |

Both satisfy the collapse condition. Every optimum loses half of the input
factors. The optimal surviving per-factor variances are respectively
$s_g=0.232558$ and $s_g=0.689655$; these are squared encoder gains, not errors.

The second row uses correlations $\rho_g=0.9$ and $\rho_b=0.1$ and the
one-third slice-width ratio used for backbones in lambda-JEPA. Matching that
ratio is not matching the paper's dataset, weights, complete architecture,
view centers, or training implementation. It is a population counterexample
to a general inference from a sliced regularizer's preferred covariance to
non-collapse of the full objective.

For a separate geometric comparison, trace-preserving rank-half covariances
have exact sliced penalties $0.00812995$ in the first setting and $0.13216280$
in the second. Both full-covariance log-determinant penalties are infinite.
The second value illustrates why the fixed-$k$ vanishing asymptotic must not
be applied to slices whose width is proportional to $d$.

## 6. What finite fresh batches change

This section concerns fresh independent Gaussian examples at a fixed encoder,
not a buffer of representations computed by changing historical encoders.

For a batch of $n\ge k+1$ objects and the centered covariance normalized by
$1/n$, the expected projected trace is multiplied by $a_n=(n-1)/n$.
The expected projected log determinant differs from the population log
determinant by a constant depending only on $n,k$. This follows from the same
Gaussian Gram-matrix calculation with $n-1$ degrees of freedom.

Therefore, up to an additive constant, the expected empirical objective has
the same form with trace coefficient $\beta a_n/2$ in place of $\beta/2$.
Its exact collapse condition becomes

$$
r(c_b-c_g)\ge(k+1)(c_b+\beta a_n/2),
$$

and its collapsed strong variance is
$\beta/[\alpha(2c_g+\beta a_n)]$. With an unbiased covariance normalized by
$1/(n-1)$, the population condition is recovered exactly. These statements
average over fresh data and frames and do not establish convergence of
stochastic gradient descent. If the equally weighted batch-mean penalty in
Appendix B.1 is also included, its expected squared norm adds exactly the
missing $1/n$ trace contribution. In that case the population boundary is
recovered exactly, up to the additive expected log-determinant constant.
Other mean weights require the corresponding trace adjustment.

## 7. Applying the same proof to view-center covariance

lambda-JEPA regularizes view centers. In a Gaussian model with $V$ views per
object, the average input view has diagonal covariance

$$
S=\mathrm{diag}(s_i),\qquad
s_i=\rho_i+\frac{1-\rho_i}{V}>0.
$$

Its encoded center has covariance $WSW^\top$. Make the invertible change of
variables $L=WS^{1/2}$. The center covariance is $LL^\top$, while alignment
becomes

$$
\frac1d\mathrm{tr}(WCW^\top)
=\frac1d\mathrm{tr}(L\widetilde C L^\top),
\qquad \widetilde C=S^{-1/2}CS^{-1/2}.
$$

The exact theorem therefore applies with effective costs
$\widetilde c_g=c_g/s_g^{\mathrm{center}}$ and
$\widetilde c_b=c_b/s_b^{\mathrm{center}}$. The superscript distinguishes
these input-center variances from the optimized encoder gains above. A change
in the normalization of the alignment term must also be absorbed into these
costs or into $\beta$.

For example, with $V=4$ and the second row's correlations, the input-center
variances are $0.925$ and $0.325$. Keeping this note's alignment normalization
gives effective costs $0.054054$ and $1.384615$. The two sides of the collapse
condition become $255.4678$ and $182.0101$, again certifying collapse in this
idealized view-center model. The transformed variable $L$ ranges over all
matrices, and annihilation of a coordinate by $L$ is equivalent to its
annihilation by $W$.

## 8. Scope and the algorithmic implication

The failure here is precise: **averaging log barriers after random low-width
projection need not retain the full-space barrier.** Increasing the number of
independent width-$k$ slices estimates the same deficient objective more
accurately; it does not change the theorem's width threshold.

A corrective sampling algorithm must therefore change what is protected or
recover the full-space objective. Importance-weighted sampling that remains
unbiased for this sliced objective cannot change its global minimizers.
Unweighted adaptive directions change the expected updates and need their own
objective or dynamical analysis. Generic spectral penalties and log-determinant
barriers already have extensive prior art, including lambda-JEPA itself.

The proof concerns all linear encoder matrices in the specified Gaussian
population model. It does not establish optimization convergence in a neural
network or preservation of nonlinear input distinctions merely from full
covariance rank. The [folding construction](GAUSSIAN_FOLDING_DRAFT.md) and
[smooth extension](SMOOTH_FOLDING_EXTENSION.md) show why those are separate
questions.

The exact identities can be checked with
[`check_sliced_barrier.py`](check_sliced_barrier.py); its fixed-seed output is
saved in [`sliced_barrier_check.json`](sliced_barrier_check.json). The numerical
check validates the formulas against independent Gaussian-frame samples. The
proof, rather than those samples, establishes the global-minimizer claim.
