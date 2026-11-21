# Gaussian folding with noisy views and a smooth joint density

**Research derivation, 2 November 2026. Novelty remains unverified.**

The [basic folding construction](GAUSSIAN_FOLDING_DRAFT.md) shows that a
representation can be perfectly Gaussian and perfectly aligned while deleting
a noisy shared bit. This extension adds independent Gaussian noise to both
views. Their joint distribution now has a smooth, everywhere positive density
and finite mutual information. Folding still deletes the bit, preserves the
entire Gaussian marginal, and can improve the training objective.

There is also a statement about **all sufficiently good objective values**:
at a fixed representation-noise level, near-minimizers cannot reliably retain
the bit when the view noise is sufficiently small. This is a population
objective statement, not a theorem about convergence of a training algorithm.

Intuitively, two views mostly agree on an arrow's undirected orientation and
only noisily agree on which end is its head. Doubling the angle turns opposite
arrows into the same representation. The output cloud still looks exactly
Gaussian, so changing how that cloud is measured cannot expose the missing bit.

## Model and notation

Fix a sign-flip probability $0<q<1/2$ and an additive view-noise level $0<\eta<1$.
Write

$$
a=\sqrt{1-\eta^2},\qquad t=a^2,\qquad
c=1-2q,\qquad r=c^2.
$$

Let the following variables be independent:

- $R\sim\chi_2$, the radius of a two-dimensional standard Gaussian;
- $\Theta\sim\mathrm{Unif}[0,\pi)$;
- a fair latent bit $B\in\{-1,+1\}$;
- independent signs $E_1,E_2$, with $\Pr(E_v=-1)=q$;
- independent noises $\varepsilon_1,\varepsilon_2\sim\mathcal N(0,I_2)$.

Set

$$
U=R(\cos\Theta,\sin\Theta),\qquad
B_v=BE_v,\qquad
X^{(v)}=aB_vU+\eta\varepsilon_v.
$$

Each individual view has law $\gamma_2=\mathcal N(0,I_2)$.
The two views are not jointly Gaussian. They form the Gaussian mixture
described below.

For a square-integrable encoder $f:\mathbb R^2\to\mathbb R^2$, define the
repository's alignment normalization and a general population objective:

$$
A(f)=\frac18\mathbb E\|f(X^{(1)})-f(X^{(2)})\|^2,
\qquad
J(f)=A(f)+\beta D(P_{f(X)},\gamma_2),\qquad \beta>0.
$$

Here $X$ denotes either single view. Assume only that $D\ge0$ and
$D(\gamma_2,\gamma_2)=0$. For example, $D$ may be a population Gaussian
distribution discrepancy. This assumption does not describe the raw expected
finite-batch SIGReg statistic, which has a nonzero target value.

All vector norms are Euclidean. The notation $\|g\|_2^2$ below means
$\mathbb E_{X\sim\gamma_2}\|g(X)\|^2$. Let $\mathrm{MMSE}(B\mid Z)$ denote
the smallest expected squared error for predicting the latent $\pm1$ bit from
$Z$, allowing any measurable decoder. The no-information error is $1$.

## 1. The joint law is smooth and has finite mutual information

Let $D_0=B_1B_2=E_1E_2$. Then

$$
\Pr(D_0=+1)=\frac{1+r}{2},\qquad
\Pr(D_0=-1)=\frac{1-r}{2}.
$$

The vector $G=B_1U$ is standard Gaussian and independent of $D_0$.
Conditional on $D_0=d$, the pair of noisy views is centered Gaussian with
covariance

$$
\begin{pmatrix}I_2&dtI_2\\dtI_2&I_2\end{pmatrix}.
$$

Since $0<t<1$, both Gaussian components have positive definite covariance.
Their mixture therefore has a smooth, everywhere positive density on
$\mathbb R^4$. Moreover, using natural logarithms,

$$
I(X^{(1)};X^{(2)})
\le I(X^{(1)};X^{(2)},D_0)
=-\log(1-t^2)<\infty.
$$

The equality uses independence of $D_0$ and the first view, and the ordinary
mutual-information formula for two-dimensional correlated Gaussian vectors
within each mixture component.

## 2. Each input still contains information about the bit

Write $x_{[2]}$ for the second coordinate of a vector and let $\Phi$ be the
standard normal cumulative distribution function. Then

$$
\mathbb E[B\mid X=x]
=c\left[2\Phi\left(\frac{a x_{[2]}}{\eta}\right)-1\right].
$$

Indeed, for the clean Gaussian vector $G=B_1U$, its second-coordinate sign is
$B_1$ almost surely, and $\mathbb E[B\mid G]=c\,\mathrm{sign}(G_{[2]})$.
The Gaussian observation channel gives
$G_{[2]}\mid X=x\sim\mathcal N(a x_{[2]},\eta^2)$, proving the formula.

It follows that the exact input Bayes MSE is

$$
\boxed{\mathrm{MMSE}(B\mid X)
=1-r\frac{2}{\pi}\arcsin(t)<1.}
$$

To verify the squared-posterior expectation, draw two clean coordinates
conditionally independently given $X$. Their marginal correlation is $a^2=t$.
The classical Gaussian sign identity gives expected sign product
$2\arcsin(t)/\pi$. Equivalently, the identity follows by measuring angular
sectors in a rotationally symmetric two-dimensional Gaussian. No approximation
or learned probe enters this MSE calculation.

## 3. Folding erases the bit without changing the marginal distribution

Use the angle-doubling map from the basic construction:

$$
F(r_0\cos\theta,r_0\sin\theta)
=r_0(\cos2\theta,\sin2\theta),\qquad F(0)=0.
$$

It preserves $\gamma_2$, is even, and is globally $2$-Lipschitz.
Consequently,

$$
F(X^{(v)})
=F(aU+\eta B_v\varepsilon_v).
$$

The transformed noises $B_v\varepsilon_v$ are jointly independent standard
Gaussians, independent of $U$ and all bits. Thus the pair of folded outputs is
independent of $B$, and

$$
\mathrm{MMSE}(B\mid F(X^{(v)}))=1.
$$

Nevertheless $P_{F(X)}=\gamma_2$, exactly as for the identity encoder. Applying
the Lipschitz bound to the two transformed noises gives

$$
\mathbb E\|F(X^{(1)})-F(X^{(2)})\|^2
\le4\eta^2\mathbb E\|\varepsilon_1-\varepsilon_2\|^2
=16\eta^2,
$$

and hence

$$
A(F)\le2\eta^2,\qquad
A(\mathrm{id})=\frac12(1-tr).
$$

Therefore folding strictly improves the objective over the identity whenever

$$
\boxed{\eta^2<\frac{1-r}{4-r}.}
$$

This comparison also holds for **any expected per-view batch regularizer**
whose value depends only on the individual view's representation distribution:
the identity and folding map induce identical marginal batch laws. It includes
the per-view finite-batch SIGReg statistic used in this repository. It does not
automatically cover a statistic that pools dependent views as independent data.

For the nonnegative population discrepancy defined above,

$$
J(F)=A(F)\le2\eta^2.
$$

Thus there are completely bit-erasing representations within $2\eta^2$ of the
best possible objective value. At a fixed positive $\eta$, this does **not**
say that $F$ is an exact global minimizer or that every exact minimizer erases
the bit without representation noise.

## 4. All low-alignment encoders have a quantitative robustness cost

Let $\xi\sim\mathcal N(0,I_2)$ be independent of the data, and let
$Z_\sigma=f(X)+\sigma\xi$, where $\sigma>0$ is a fixed absolute noise scale.
For every square-integrable encoder,

$$
\boxed{
\mathrm{MMSE}(B\mid Z_\sigma)
\ge
\max\left\{
1-r\frac{2}{\pi}\arcsin(t),\quad
1-\frac{4r A(f)}{(1-rt)\sigma^2}
\right\}.}
$$

The first term is the input Bayes MSE: encoding and adding independent noise
cannot improve on observing $X$ itself. The second term ties the downstream
cost directly to alignment.

### Proof: alignment controls the encoder's odd part

Decompose $f=e+o$, where

$$
e(x)=\frac{f(x)+f(-x)}2,\qquad
o(x)=\frac{f(x)-f(-x)}2.
$$

The odd part distinguishes antipodal inputs; the even part cannot.
Let $Q_t$ be the Gaussian noise operator

$$
(Q_tg)(x)=\mathbb E_\zeta g(tx+\sqrt{1-t^2}\,\zeta),
\qquad \zeta\sim\gamma_2.
$$

The cross-view conditional-expectation operator is

$$
T=\frac{1+r}{2}Q_t+\frac{1-r}{2}Q_{-t}.
$$

It acts as $Q_t$ on even functions and $rQ_t$ on odd functions. These two
subspaces are orthogonal in Gaussian $L^2$. The operator $Q_t$ is a
contraction, and its norm on mean-zero functions is at most $t$.
One direct verification expands in orthonormal Hermite polynomials:
$Q_tH_\alpha=t^{|\alpha|}H_\alpha$. This eigenvalue identity follows by
conditioning the generating function
$\exp(u^\top x-\|u\|^2/2)$. Since odd functions have mean zero,

$$
\begin{aligned}
4A(f)
&=\langle f,(I-T)f\rangle\\
&=\langle e,(I-Q_t)e\rangle
  +\langle o,(I-rQ_t)o\rangle\\
&\ge(1-rt)\|o\|_2^2.
\end{aligned}
$$

Here the inner product is the Gaussian expectation of the vector dot product.

### Proof: weak odd signals cannot survive fixed Gaussian noise

For a single observed view, set
$S=\mathrm{sign}(X_{[2]})$ and $V=SX$.
Because $X\sim\gamma_2$, the sign $S$ is fair and independent of the
upper-half-plane vector $V$. The posterior from Section 2 becomes

$$
\mathbb E[B\mid S,V]=cS h(V),\qquad
h(v)=2\Phi(a v_{[2]}/\eta)-1\in[0,1].
$$

Give $V$ to the decoder, which can only decrease its error. Conditional on
$V=v$, the noisy code is a binary Gaussian channel with equiprobable means
$f(v)$ and $f(-v)$. If $m=\mathbb E[S\mid Z_\sigma,V]$, Pinsker's inequality
for the posterior fair-bit divergence gives

$$
\mathbb E[m^2\mid V=v]
\le2I(S;Z_\sigma\mid V=v)
\le\frac{\|o(v)\|^2}{\sigma^2}.
$$

For the last inequality, use the Gaussian reference distribution centered at
$e(v)$ with covariance $\sigma^2I_2$. Each conditional Gaussian has
KL divergence $\|o(v)\|^2/(2\sigma^2)$ to that reference; the average
reference KL upper-bounds the mutual information. Logarithms are natural.

The conditional Markov structure gives
$\mathbb E[B\mid Z_\sigma,V]=c h(V)m$. Therefore

$$
\begin{aligned}
\mathrm{MMSE}(B\mid Z_\sigma)
&\ge\mathrm{MMSE}(B\mid Z_\sigma,V)\\
&=1-r\,\mathbb E[h(V)^2m^2]\\
&\ge1-\frac{r\|o\|_2^2}{\sigma^2}\\
&\ge1-\frac{4r A(f)}{(1-rt)\sigma^2}.
\end{aligned}
$$

We used that $\|o(x)\|^2$ is even, so its expectation over $V$ equals its
expectation under the full Gaussian marginal. This proves the bound.

## 5. Consequence for near-minimizers of the complete objective

Let the encoder class contain $F$, and suppose $f$ is within $\delta\ge0$ of
the infimum of $J$ over that class. Existence of a global minimizer is not
required. Nonnegativity of the discrepancy and the folded comparator give

$$
A(f)\le J(f)\le\inf_g J(g)+\delta\le2\eta^2+\delta.
$$

Consequently,

$$
\boxed{
\mathrm{MMSE}(B\mid f(X)+\sigma\xi)
\ge
\max\left\{
1-r\frac{2}{\pi}\arcsin(t),\quad
1-\frac{4r(2\eta^2+\delta)}{(1-rt)\sigma^2}
\right\}.}
$$

At fixed $q$ and fixed $\sigma>0$, as $\eta^2+\delta\to0$ the lower bound
approaches the no-information MSE $1$. Meanwhile the original input Bayes MSE
approaches $1-r=4q(1-q)<1$. Every dataset with positive $\eta$ still has a
smooth positive joint density and finite mutual information.

This is a robustness theorem. It does not assert noiseless information erasure
for every near-minimizer. Nor does it identify injected Gaussian noise with
noise present in an actual training run. Scaling noise by representation RMS
instead of a fixed absolute $\sigma$ requires an additional scale bound.

## Relation to the papers and the proposed remedy

The distinction is between the distribution of codes and which input
distinctions they retain. The fold preserves an entire Gaussian distribution,
so a better estimator, a different discrepancy that vanishes at that target,
or more informative output projection directions cannot distinguish it from
the identity through marginal geometry alone. The strict objective comparison
uses this fact, not a defect in any particular finite-slice estimator.

The broader tension between invariance and information preservation is known;
see [What Should Be Equivariant in Self-Supervised Learning](https://openaccess.thecvf.com/content/CVPR2022W/L3D-IVU/html/Xie_What_Should_Be_Equivariant_in_Self-Supervised_Learning_CVPRW_2022_paper.html).
Gaussian maximal-correlation bounds also appear in
[InfoNCE Induces Gaussian Distribution](https://arxiv.org/abs/2602.24012).
We do not claim those principles, Hermite identities, or information inequalities
as new. The candidate contribution is the combined explicit Gaussian folding
construction, smooth-density extension, and quantitative robust downstream bound;
its novelty still requires a fuller literature review.

A remedy must compare retained information with something outside the current
code distribution, or impose a suitable global injectivity constraint. The
[nonlinear innovation draft](NONLINEAR_INNOVATION_DRAFT.md) develops
input-relative predictive-coverage ideas. Such a guarantee must also state its
witness class, statistical accuracy, representation capacity, and optimization
assumptions; a finite trained critic is not an exhaustive information test.
