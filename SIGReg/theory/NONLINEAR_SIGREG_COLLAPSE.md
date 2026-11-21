# A nonlinear collapse theorem for the actual SIGReg objective

**Research derivation, 2 November 2026.** This extends selective factor removal
to a broad class of nonlinear encoders, using the same Gaussian paired-view
model and expected finite-batch SIGReg statistic as the original linear proof.
It has a different, conservative sufficient condition. It does **not** extend
the earlier dimension-to-batch threshold to arbitrary neural networks.

## The result in plain language

Take any encoder, including a nonlinear one. Average its outputs over all
possible values of the weaker input factors, keeping the stronger factors
fixed. This produces another encoder that ignores the weaker factors.

That averaging improves agreement between views. We can bound how much it
could worsen SIGReg, without assuming Gaussian encoder outputs. If the
agreement benefit exceeds that bound, **every encoder that uses the weaker
factors can be improved by deleting that dependence**.

Consequently, every optimum in a class closed under this averaging operation
ignores the weaker factors. We establish existence of such optima in the class
of all centered nonlinear encoders with any fixed positive Lipschitz bound.
A second condition ensures that the optimum is not constant: it retains some
variation while completely removing the weaker group.

For example, use cross-view correlations $0.6$ and $0.2$, batch size $N=32$,
and regularization weight $\lambda=0.0044$. The inequalities below certify
nonconstant, weak-factor-omitting optima for **every dimension and group split**
with $1\le r<d$. In particular, an equal split loses dependence on half the
input coordinates. These settings differ from the original linear certificate.

There is an important nonlinear distinction: a curve can have a full-rank
covariance matrix. The conclusion is loss of input factors and intrinsic
degrees of freedom. It is not a general claim that output covariance has rank
at most $r$.

## 1. Data, encoder, and the unchanged objective

Let $d\ge2$ and $1\le r<d$. Paired views are jointly Gaussian, with standard
Gaussian marginals and cross-covariance

$$
\mathbb E[X^{(1)}(X^{(2)})^\top]
=\mathrm{diag}(\rho_g I_r,\rho_b I_{d-r}),
\qquad 0<\rho_b<\rho_g<1.
$$

Write $X=(X_g,X_b)$ for either view. The groups are independent within each
view, and their paired processes are independent. Define

$$
c_g=\frac{1-\rho_g}{2},\qquad
c_b=\frac{1-\rho_b}{2},\qquad
\beta=\frac\lambda{1-\lambda},\qquad 0<\lambda<1.
$$

The encoder $f:\mathbb R^d\to\mathbb R^d$ is any measurable square-integrable
function. Its agreement contribution is

$$
A(f)=\frac1{4d}\mathbb E\|f(X^{(1)})-f(X^{(2)})\|^2.
$$

This is one quarter of the view-agreement MSE per representation coordinate.
For $a$ uniform on the unit sphere and $N\ge2$ independent objects in each
view, SIGReg uses the empirical characteristic function along $a$.
Let $\phi_f(a,t)=\mathbb E e^{it a^\top f(X)}$ and
$\phi_*(t)=e^{-t^2/2}$. Its exact expected finite-batch score is

$$
R_N(f)=\mathbb E_a\sum_\ell w_\ell\left[
(N-1)|\phi_f(a,t_\ell)|^2
-2N\phi_*(t_\ell)\mathrm{Re}\,\phi_f(a,t_\ell)
+N\phi_*(t_\ell)^2+1\right].
$$

This follows by taking the expectation of
$N|\widehat\phi_f-\phi_*|^2$. It does not assume Gaussian output features.
The viewwise scores are averaged, rather than treating correlated views as
independent objects. Both views have the same marginal law, so the displayed
expectation is their averaged expectation as well.

The objective is exactly

$$
J(f)=A(f)+\beta R_N(f).
$$

As in the original theorem, $t_\ell=3\ell/16$, $\ell=0,\ldots,16$, and
$w_\ell=(3/16)e^{-t_\ell^2/2}$ times 1 at the two endpoints and 2 at the
interior nodes. No Gaussian-output constraint or covariance-only replacement
is being introduced.

## 2. The sufficient condition

Define scalar kernels and constants

$$
\begin{aligned}
k(y)&=\sum_\ell w_\ell\cos(t_\ell y),\\
k_*(y)&=\sum_\ell w_\ell\phi_*(t_\ell)\cos(t_\ell y),\\
Q_2&=\sum_\ell w_\ell t_\ell^2,\\
D_N&=(N-1)Q_2-N\sum_\ell w_\ell\phi_*(t_\ell)t_\ell^2.
\end{aligned}
$$

Choose any certified upper bound $B$ satisfying $k_*''(y)\le B$ for all real
$y$, and put

$$
L_N=(N-1)Q_2+NB,\qquad \delta=c_b-\beta L_N.
$$

A simple analytic choice is $B=\sum_\ell w_\ell\phi_*(t_\ell)t_\ell^2$.
For the implemented finite quadrature, a tighter global bound is $B=0.41$.
Section 7 gives its reproducible interval certificate, including coverage of
points between the grid nodes.

**Selective-removal theorem.** If

$$
\boxed{\beta L_N<c_b,}
$$

then every square-integrable encoder satisfies

$$
\boxed{J(f)-J(\bar f)
\ge\frac\delta d\mathbb E\|f(X)-\bar f(X_g)\|^2,\qquad
\bar f(X_g)=\mathbb E[f(X)\mid X_g].}
$$

Thus every attained global minimizer over a class closed under this conditional
averaging is independent of the weaker inputs. More strongly, every encoder
with nonzero weak dependence admits a strictly better comparison encoder.
This improvement statement does not need existence of a minimizer.

To additionally rule out all constant encoders, it suffices that

$$
\boxed{\beta D_N>c_g.}
$$

When $D_N>0$, the combined interval is

$$
\boxed{\frac{c_g}{D_N}<\beta<\frac{c_b}{L_N}.}
$$

These are sufficient conditions, not a sharp characterization. Unlike the
linear theorem, this bound has no dimension-dependent improvement: the
dimension normalizations cancel in this uniform nonlinear comparison.

## 3. Proof: averaging removes disagreement

Let $h=f-\bar f$. Conditional centering gives
$\mathbb E[h\mid X_g]=0$. Define the Gaussian conditional-expectation operator
$Tu(x)=\mathbb E[u(X^{(2)})\mid X^{(1)}=x]$.

Normalized multivariate Hermite polynomials form an orthonormal basis. A mode
with degrees $\alpha_i$ has eigenvalue $\prod_i\rho_i^{\alpha_i}$ under $T$;
this follows by conditioning the Gaussian generating function. Conditional
centering removes exactly the modes involving only stronger coordinates.
Every remaining mode contains a weaker coordinate and therefore has eigenvalue
at most $\rho_b$. Consequently,

$$
\mathbb E\langle h(X^{(1)}),h(X^{(2)})\rangle
\le\rho_b\mathbb E\|h(X)\|^2.
$$

The stronger-only functions and their orthogonal complement are invariant
under $T$. All cross terms between $\bar f$ and $h$ therefore vanish in the
agreement loss. It follows that

$$
\begin{aligned}
A(f)-A(\bar f)
&=\frac1{2d}\left[\mathbb E\|h\|^2
-\mathbb E\langle h(X^{(1)}),h(X^{(2)})\rangle\right]\\
&\ge\frac{c_b}{d}\mathbb E\|h\|^2.
\end{aligned}
$$

No restriction on the nonlinear Hermite degrees is imposed.

## 4. Proof: SIGReg cannot oppose that averaging strongly enough

Let $X'$ be an independent object with the same single-view law as $X$.
The characteristic-function expression in Section 1 is equivalently

$$
R_N(f)=(N-1)\mathbb E_{a,X,X'}k(a^\top[f(X)-f(X')])
-2N\mathbb E_{a,X}k_*(a^\top f(X))+C_N,
$$

where $C_N$ is independent of $f$. Direct differentiation gives
$k''\ge-Q_2$ and, by the choice of $B$, $k_*''\le B$. Hence

$$
k(u+v)\ge k(u)+k'(u)v-\frac{Q_2}2v^2,
$$

$$
k_*(u+v)\le k_*(u)+k_*'(u)v+\frac B2v^2.
$$

For the first inequality, use
$u=a^\top[\bar f(X_g)-\bar f(X'_g)]$ and
$v=a^\top[h(X)-h(X')]$. The linear term has zero expectation conditional
on $X_g,X'_g$. Independence of objects and $\mathbb Eh=0$ give
$\mathbb E v^2=2\mathbb E(a^\top h)^2$.

For the second inequality, use $u=a^\top\bar f(X_g)$ and
$v=a^\top h(X)$. Again the linear term vanishes by conditional centering.
Multiplying by the two coefficients in $R_N$ yields

$$
R_N(f)-R_N(\bar f)
\ge-[(N-1)Q_2+NB]\,\mathbb E_{a,X}(a^\top h)^2
=-\frac{L_N}{d}\mathbb E\|h\|^2.
$$

The last equality uses $\mathbb E[aa^\top]=I_d/d$. Combining this inequality
with the agreement bound proves the theorem.

## 5. Nonconstant optima exist in a broad nonlinear class

For any fixed $K>0$, consider all globally $K$-Lipschitz encoders satisfying
$\mathbb Ef(X)=0$. Conditional averaging preserves both properties: couple
the same $X_b$ when comparing two stronger inputs to obtain

$$
\|\bar f(x_g)-\bar f(y_g)\|\le K\|x_g-y_g\|.
$$

This class is compact in $L^2$ under the Gaussian input law. Indeed, centering
and Lipschitz continuity imply
$\|f(0)\|\le K\mathbb E\|X\|$ and
$\|f(x)\|\le K(\|x\|+\mathbb E\|X\|)$ uniformly over the class.
Arzelà–Ascoli on successive compact balls gives a locally uniform subsequence;
the displayed Gaussian-square-integrable bound upgrades this to $L^2$
convergence. The limit remains centered and $K$-Lipschitz.

The objective is continuous in $L^2$: agreement is a continuous quadratic
form, and the characteristic functions are continuous under $L^2$ convergence,
with uniform boundedness and finitely many frequencies. Thus a global minimum
is attained in this class. The selective-removal theorem applies to every one
of its global minimizers.

To show that these minima are nonconstant, consider
$f_\varepsilon(X)=\sqrt\varepsilon X_1e_1$, where coordinate 1 is stronger.
For sufficiently small positive $\varepsilon$, this is feasible for every
$K>0$. Its objective has expansion

$$
J(f_\varepsilon)=J(0)
+\frac\varepsilon d(c_g-\beta D_N)+o(\varepsilon).
$$

This follows by differentiating the Gaussian projection score at variance
zero: $G_N'(0)=-D_N$. Therefore $\beta D_N>c_g$ gives a nonconstant
encoder strictly better than zero. In the centered class, zero is the only
constant encoder. Even without centering, every constant $b$ has
$R_N(b)\ge R_N(0)$ because $\cos(t a^\top b)\le1$ and all the target
coefficients are nonnegative. The same witness excludes constant minima in
any larger class containing it.

## 6. What kind of collapse this establishes

Every optimum in the Lipschitz class is of the form $f(X)=g(X_g)$.
Equality initially holds almost surely. Continuity and the full support of the
Gaussian input extend it everywhere. Thus the output is a Lipschitz image of
only $r$ input coordinates. Its intrinsic dimension is at most $r$, and its
Jacobian has rank at most $r$ wherever the encoder is differentiable.

Its covariance need not have rank at most $r$. For instance,
$(\sin X_1,\cos X_1-e^{-1/2})$ depends on one scalar but has two positive
covariance eigenvalues. A curved one-dimensional representation can vary along
both coordinate axes. This is why the linear covariance-rank statement must
not be copied unchanged into a nonlinear theorem.

In the repository's latent-factor model
$X_i=\sqrt{\rho_i}S_i+\sqrt{1-\rho_i}\varepsilon_i$, each weaker latent
$S_i$ is independent of $X_g$. At an optimum it is therefore independent of
the representation, giving exact Bayes prediction MSE $1$, compared with
$1-\rho_b$ from the original input view. This is information loss even for an
unrestricted decoder, not merely a difficult linear probe.

### Near-optima and representation noise

Let $J_*$ be the infimum in an averaging-closed class and
$J(f)\le J_*+\epsilon$. Then the improvement inequality implies

$$
\boxed{\frac1d\mathbb E\|f(X)-\mathbb E[f(X)\mid X_g]\|^2
\le\frac\epsilon\delta.}
$$

Small nonzero dependence alone does not prove information loss from a
noiseless representation. With independent additive representation noise
$Z=f(X)+\sigma\xi$, $\xi\sim\mathcal N(0,I_d)$, $\sigma>0$, it does give
a downstream guarantee. Let $m=d-r$ and let $D_b$ be the average Bayes MSE
across the $m$ unit-variance weaker latent factors. Then

$$
\boxed{D_b\ge\max\left\{1-\rho_b,
\exp\left(-\frac{d\epsilon}{m\delta\sigma^2}\right)\right\}.}
$$

To prove this, reveal $X_g$ to the decoder, which can only help it. Conditional
on $X_g$, compare the noisy output law with
$\mathcal N(\bar f(X_g),\sigma^2I_d)$. The Gaussian KL formula gives

$$
I(S_b;Z,X_g)\le I(X_b;Z\mid X_g)
\le\frac{\mathbb E\|h\|^2}{2\sigma^2}.
$$

For an $m$-dimensional standard Gaussian target, the maximum-entropy bound on
the estimation residual gives $I(S_b;Z,X_g)\ge(m/2)\log(1/D_{\rm oracle})$,
where $D_{\rm oracle}$ is the average Bayes MSE with $X_g$ revealed. Combining
the bounds, and using $D_b\ge D_{\rm oracle}$, proves the exponential term.
The input-view Bayes MSE $1-\rho_b$ supplies the other term by data processing.
This is a fixed absolute noise level and an average latent-factor MSE, not an
empirical probe score or a guarantee about each factor separately.

## 7. Certified constants and concrete settings

For the specified quadrature,

$$
Q_2\approx2.4318413681,\qquad
\sum_\ell w_\ell\phi_*(t_\ell)t_\ell^2\approx0.8858028480.
$$

The script [check_nonlinear_sigreg.py](check_nonlinear_sigreg.py) certifies
$k_*''(y)\le0.41$ for **every** real $y$ using interval arithmetic.
In the periodic coordinate $\theta=(3/16)y$, write
$k_*''(y)=-\sum_\ell b_\ell\cos(\ell\theta)$, where
$b_\ell=w_\ell\phi_*(t_\ell)t_\ell^2\ge0$. On a uniform grid of 2,048
points in one period, every point lies within angular distance $\pi/2048$
of a grid node. The derivative bound $\sum_\ell\ell b_\ell$ therefore
bounds the possible increase between nodes. Interval evaluations of both
the grid values and this error bound give a strict upper bound below $0.41$.
This is not an uncertified sampled maximum.

The following examples all use $\rho_g=0.6$, $\rho_b=0.2$, hence $c_g=0.2$
and $c_b=0.4$, and the certified $B=0.41$.

| Batch size $N$ | Weight $\lambda$ | Weak-removal margin $c_b-\beta L_N$ | Strong-variance slope at zero $c_g-\beta D_N$ |
|---:|---:|---:|---:|
| 32 | 0.0044 | 0.00884777 | -0.00789687 |
| 256 | 0.00053 | 0.01550406 | -0.00858818 |

A positive third column guarantees weaker-factor removal; a negative fourth
column rules out constant optima. These are theorem constants and objective
slopes, not MSEs. For either row, every $d\ge2$ and $1\le r<d$ is allowed.
The exact interval enclosures and source hash are saved in
[nonlinear_sigreg_checks.json](nonlinear_sigreg_checks.json).

Run from the repository root:

```bash
.venv/bin/python SIGReg/theory/check_nonlinear_sigreg.py
```

The checker uses `mpmath`, listed in the project's requirements. It also
independently evaluates the actual finite-batch statistic for a bounded
nonlinear sine/cosine encoder and its conditional average, comparing their
objective difference with the theorem's bound. The proof is analytic;
the interval computation certifies the quadrature constants, while the
Monte Carlo comparison is a numerical check rather than a proof.

## 8. Scope relative to the earlier results

- This is the actual expected finite-batch per-view SIGReg objective, with
  arbitrary nonlinear output distributions. It is not the covariance-only
  Hermite objective and not the arrow-folding example.
- The collapse inequality applies to any averaging-closed encoder class.
  Existence and intrinsic-dimension statements are supplied for centered
  globally Lipschitz encoders. A fixed finite CNN architecture need not be
  closed under conditional averaging, so this is not a theorem about every
  optimum in that particular parameterized architecture.
- An injective rendering of the Gaussian inputs into images preserves the
  function-level factor-removal result for unrestricted measurable image
  encoders. It does not automatically preserve Lipschitz constants or establish
  a result for a fixed CNN, natural images, or arbitrary augmentation laws.
- The earlier $d=4096,N=256,\lambda=0.05$ **linear** certificate is not covered
  by this nonlinear sufficient condition. The present extension requires a
  different weight regime; we have not proved the old dimension-to-batch
  threshold for all nonlinear encoders.
- This is a derivation for the project, not an established novelty claim.
  It uses classical Gaussian conditional-expectation spectra and the
  characteristic-function/kernel representation already studied in
  [KerJEPA](https://arxiv.org/abs/2512.19605). The contribution here is the
  explicit conditional-removal inequality and its consequences for this loss.
