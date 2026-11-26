# A concrete contribution: preserve the anti-collapse force when sampling

**Chosen proposal — 2 November 2026.**

The failure to address is **missing dimensions being hidden by random
projection**. The proposed algorithm is **persistent sampling of directions
that grow in low-variance regions**. It estimates the gradient of a full
spectral penalty without replacing that penalty by a weaker projected one.

The contribution is the failure theorem and the analysis of the sampler coupled
to learning. Log-determinant regularization and Gaussian sampling are established
tools; we do not claim to invent either. This document replaces the earlier menu
of research directions with one specified method, its proofs, and its limits.

## 1. The failure, intuitively

Imagine a cloud of representations becoming flat. Random projections mix its
flat directions with directions that still have variation. A typical projection
can look healthy even after many dimensions have disappeared.

Our [original SIGReg theorem](FAILURE_MODES.md) shows that this can make discarding
the weaker factor group optimal, even after averaging over **all** directions.
More random samples cannot fix that population objective.

There is a sharper related result. A full log-determinant penalty becomes
infinite when any covariance eigenvalue reaches zero. But **taking a random
low-dimensional projection before computing the log-determinant removes that
barrier**. A flat cloud can still fill every sampled subspace.

This matters for [λ-JEPA](https://arxiv.org/html/2609.35288v2): its ideal full
spectral penalty has an anti-collapse barrier when the numerical stabilizer
is zero, while Appendix B implements random subspaces and a positive stabilizer.
A positive stabilizer also makes the unsliced penalty finite at collapse; the
theorem below isolates what random compression changes even without that
additional effect. Proposition B.1 establishes the same preferred covariance for the
regularizer alone. That does not establish the same behavior when the
regularizer competes with agreement.

The geometric blind spot applies to the output covariance of either a linear
or nonlinear encoder. The theorem about **which input factors the optimum
discards** below is specifically for the linear Gaussian model.

### The precise result

Use the repository's Gaussian paired-view model, a square unrestricted linear
encoder, and agreement cost $c_g=(1-\rho_g)/2$ for stronger factors and
$c_b=(1-\rho_b)/2$ for weaker ones. There are $r$ stronger factors among $d$.
Let $Q$ be a uniformly random orthonormal frame with $k$ columns. Consider

$$
J_k(W)=\frac1d\mathrm{tr}(WCW^\top)
+\frac{\beta}{2k}\mathbb E_Q\left[
\mathrm{tr}(Q^\top WW^\top Q)-k
-\log\det(Q^\top WW^\top Q)\right].
$$

Here $C$ is diagonal with the agreement costs. The first term is one quarter of
the view-to-view representation MSE per coordinate. The whole expression is a
composite objective, not MSE or MAE.

**Theorem.** For $r>k+1$, every global minimizer discards all weaker factors
if and only if

$$
r(c_b-c_g)\ \ge\ (k+1)(c_b+\beta/2).
$$

The optimum input Gram matrix is unique. At collapse, its stronger-factor gain
squared is $\beta d/[r(2c_g+\beta)]$ and its weaker-factor gain is zero.
Replacing the sliced penalty by the full log-determinant gives strictly
positive gains for every factor instead.

For $d=4096$, $r=2048$, $k=128$, correlations $0.6$ and $0.2$, and
$\beta=1/19$, the two sides are **409.6 versus 54.9947**: collapse is certified.
These numbers are terms in a mathematical inequality, not prediction errors.

The [complete proof](../theory/SLICED_BARRIER_PROOF.md) also handles finite fresh
Gaussian batches with the corresponding mean term, and the change of variables
needed for penalties on view averages. This is a controlled specialization,
**not a claim that the published λ-JEPA training runs collapse**. Its historical
buffer, nonlinear networks, and numerical stabilization are not this theorem.

## 2. The algorithm: let the measuring directions adapt

Keep a small collection of persistent, unnormalized vectors $u_1,\ldots,u_m$.
Think of each as a measuring direction with an adjustable strength.

- In a direction where representations already vary a lot, shrink the vector.
- In a direction with little variation, shrink it less.
- Add random motion so the vectors keep exploring.

Weak directions consequently receive larger weights. Crucially, **retain the
vector lengths**: normalizing them back to unit length removes the identity
that makes the method work.

For a fixed encoder with centered output covariance $\Sigma\succ0$, the ideal
continuous sampler is

$$
du=-\Sigma u\,dt+\sqrt2\,dB_t.
$$

$B_t$ is standard Brownian motion. This is the classical Ornstein–Uhlenbeck
process. Its stationary distribution is

$$
u\sim\mathcal N(0,\Sigma^{-1}).
$$

Thus an output direction with variance $s$ receives mean squared sampling
weight $1/s$. As that direction shrinks, its protection increases.

### What objective it targets

Use the existing full spectral objective

$$
J_{\mathrm{full}}(\theta)
=A(\theta)+\frac{\beta}{2d}
\left[\mathrm{tr}(\Sigma_\theta)-\log\det\Sigma_\theta-d\right].
$$

A mean penalty can be added separately. The new choice is how to estimate the
spectral gradient. At sampler equilibrium,

$$
\mathbb E_u\left[\partial_\theta
\left(u^\top\Sigma_\theta u\right)\right]
=\mathrm{tr}\left(\Sigma_\theta^{-1}\partial_\theta\Sigma_\theta\right)
=\partial_\theta\log\det\Sigma_\theta,
$$

where $u$ is held fixed during differentiation. This identity applies to
**nonlinear encoders as well as linear ones**, whenever the covariance is
positive definite and the derivatives exist.

This changes SIGReg's regularizer to a known spectral target. It is **not** an
unbiased sampling improvement to the unchanged uniform-slice SIGReg objective.
Relative to full spectral regularization, it changes the gradient estimator
instead of changing the target to a random-subspace loss.

### A concrete training step

1. Keep the current encoder fixed while updating the persistent vectors on a
   fresh batch. For sampler step size $h$, use
   $u_j\leftarrow u_j-h\widehat\Sigma_Au_j+\sqrt{2h}\,\xi_j$,
   with independent standard Gaussian $\xi_j$.
2. Draw an independent training batch. Hold the vectors fixed and differentiate
   the following **gradient surrogate**:

$$
\widehat A_B+\frac{\beta}{2d}\mathrm{tr}(\widehat\Sigma_B)
-\frac{\beta}{2dm}\sum_{j=1}^m u_j^\top\widehat\Sigma_Bu_j.
$$

3. Update the encoder, then continue from the current vectors rather than
   restarting them uniformly.

Use an unbiased covariance estimate, for example the centered sample covariance
with denominator $n-1$. Matrix-vector multiplication can be computed from
features directly: $\widehat\Sigma u=Z_c^\top(Z_cu)/(n-1)$. No dense covariance
inverse or eigendecomposition is required. The projection work is $O(ndm)$ and
the persistent vector storage is $O(dm)$. Individual minibatches may have $n<d$;
they supply products, not an inverse of their singular covariance.
The population or full-dataset covariance must still be positive definite for
the stationary identity. In particular, a fixed dataset containing fewer than
$d+1$ feature vectors cannot have a full-rank centered empirical covariance.

**Small batches introduce a real stability cost.** Repeatedly using one
rank-deficient batch leaves its nullspace undamped: the measuring vectors
perform a random walk there. Fresh independent batches can supply damping in
different directions, but noisy covariance products still change stability and
the stationary second moment. For a frozen encoder with Gaussian outputs of
covariance $I_d$, batch size $n$, and the unbiased centered covariance, the
Euler sampler has a finite stationary second moment exactly when
$0<h<2(n-1)/(n+d)$. Thus its permitted step size can scale as $n/d$.
The [proof and exact bias formula](../theory/PRECISION_SAMPLER_PROOF.md#rank-deficient-minibatches-are-not-free)
make this limitation explicit. The per-step cost above is not a guarantee of
dimension-independent cost to obtain accurate inverse-covariance weights.

**The surrogate's value is not a log-determinant estimate.** At equilibrium
$\mathbb E[u^\top\Sigma u]=d$. Its detached derivative is the desired quantity.
Report actual covariance eigenvalues or an independent spectral-objective
estimate when evaluating the method.

## 3. A learning-dynamics guarantee, not just a stationary-sampler argument

A sampler that adapts too slowly could let a feature shrink before protecting
it. We therefore analyze the encoder and sampler together.

In the population diagonal linear model, write $s_i>0$ for the encoder gain
squared and $q_i\ge0$ for the sampler's mean squared weight in that direction.
With a rescaling of time, their coupled equations are

$$
\dot s_i=2s_i(q_i-a_i),\qquad
\dot q_i=\kappa(1-s_iq_i),\qquad
a_i=1+\frac{2c_i}{\beta}.
$$

$\kappa>0$ controls sampler speed relative to learning. These are population,
infinite-particle equations with a diagonal encoder; they do not assume that
the sampler equilibrates instantly.

**Theorem.** For every $s_i(0)>0$, $q_i(0)\ge0$, and $\kappa>0$, the solution
exists for all time, stays bounded away from collapse, and converges to

$$
s_i^*=\frac{\beta}{\beta+2c_i}>0,\qquad q_i^*=1/s_i^*.
$$

The proof is short. The nonnegative function

$$
L_i=a_is_i-1-\log(a_is_i)+\frac{(q_i-a_i)^2}{\kappa}
$$

satisfies $\dot L_i=-2s_i(q_i-a_i)^2\le0$. Its sublevel sets keep $s_i$ away
from zero, and the only invariant state with zero dissipation is the stated
equilibrium. In particular,

$$
s_i(t)\ge\frac{\exp[-1-L_i(0)]}{a_i}.
$$

This conservative bound makes the timescale issue explicit: a badly initialized,
slow sampler can permit substantial transient suppression. Eventual recovery
and good conditioning throughout training are different guarantees.

The same all-speed result holds for an initially scaled orthogonal linear
encoder and isotropic sampler, even when the input correlations have arbitrary
eigenvectors. This initialization does not need to know those eigenvectors;
the proof simply expresses the dynamics in their basis.

### Unrestricted linear encoders: a separate theorem

The same conclusion also has an all-matrix proof under a sufficient sampler-speed
condition. Define $D=I_d+2C/\beta$, $\Sigma=WW^\top$, and let $Q$ now denote the
sampler's second-moment matrix, not the random frame used in Section 1. The
population dynamics are

$$
\dot W=QW-WD,\qquad
\dot Q=\kappa\left[I_d-\frac{\Sigma Q+Q\Sigma}{2}\right].
$$

For every invertible initial $W$ and positive-definite initial $Q$, an explicit
finite lower bound on $\kappa$, calculated from the initial state, ensures
that covariance stays bounded away from zero for all time and

$$
W(t)^\top W(t)\longrightarrow D^{-1}.
$$

This includes arbitrary initial rotations. It does not require the encoder
and sampler to stay diagonal. The proof uses a second energy function and a
bound on how fast the sampler must track the moving encoder. That sufficient
bound can be very large; it establishes a guarantee, not an efficient tuning
rule. The diagonal theorem above is stronger about sampler speed: every
$\kappa>0$ works there.

See [both proofs, the explicit condition, and approximation errors](../theory/PRECISION_SAMPLER_PROOF.md).

## 4. What protection buys downstream

In the original square linear Gaussian model, every full-spectral optimum has
positive gain on every input factor. Without representation noise, this
preserves all information in the input view.

With independent Gaussian representation noise of variance $\sigma^2$ per
coordinate, the exact Bayes MSE for a unit-variance latent factor is

$$
\mathrm{MSE}_i=1-\rho_i+
\frac{\rho_i\sigma^2}{s_i^*+\sigma^2}.
$$

For the weaker correlation $\rho_i=0.2$, $\beta=1/19$, and absolute noise
standard deviation $\sigma=0.03$, the variance is $s_i^*=0.0617284$ and
latent-factor prediction MSE is approximately **0.8029**. Exact removal gives
MSE **1**; access to the noiseless input view gives MSE **0.8**. These are
analytic model predictions, not measured neural-network results.

For nonlinear encoders, full covariance rank does not imply retention of every
latent factor. The guarantee is geometric. The earlier folding and repeated-
feature examples remain relevant limits. In particular, discarding arrow
direction is correct if the augmentation declares it irrelevant; that example
is not the failure on which this proposal rests.

## 5. What is established, and what is not claimed

| Statement | Status |
|---|---|
| Random-subspace trace–logdet can have only selectively collapsed linear optima | Proved here for the stated model; complete sharp threshold and proof supplied. |
| Equilibrated precision samples give the full logdet gradient for nonlinear encoders | Exact identity under the stated regularity assumptions; uses established Gaussian sampling. |
| The encoder–sampler dynamics avoid collapse and converge without instantaneous equilibration | Proved for diagonal population dynamics at any positive sampler speed, and unrestricted linear population dynamics under an explicit sufficient speed condition. |
| Finitely many particles can protect a scalar mode over a fixed time interval | A quantitative high-probability variance floor is proved for the continuous-time scalar system, with exact population covariance. This is not an Euler/minibatch SGD guarantee. |
| A finite set of Euler-updated probes gives exactly unbiased gradients | **False in general.** Discretization, sampling lag, and minibatch noise introduce error. |
| The method recovers an exactly zero diagonal encoder mode | **Not guaranteed.** The dynamics require positive initial gain. |
| Finite-particle SGD on arbitrary neural networks converges or improves ImageNet accuracy | **Not established.** No such experiments or guarantees are reported here. |

For a frozen covariance, Euler sampling alone gives variance
$1/(s-hs^2/2)$ in a mode of variance $s$, and needs $0<h<2/s$.
Minibatch covariance noise adds another error. These are approximation effects
to quantify, not details that can be hidden behind the stationary identity.

## 6. Prior art and the defensible contribution

| Closest work | Relationship to this proposal |
|---|---|
| [LeJEPA / SIGReg](https://arxiv.org/abs/2511.08544) | Our original selective-collapse result concerns its expected random-direction objective. Changing an unbiased sampler alone cannot change those optima. |
| [KerJEPA](https://arxiv.org/abs/2512.19605) | Kernel interpretation and integrated-direction estimation are already developed there. We are not proposing another characteristic kernel or a better estimator of the same sliced discrepancy. |
| [VISReg](https://arxiv.org/abs/2606.02572) | Separates scale from shape. We do not claim its entire objective has the sharp failure threshold proved here. |
| [Shared Gaussianization](https://arxiv.org/abs/2610.10299) | Uses paired-view construction and analyzes alignment costs. Our contribution is a different, specifically spectral sampling issue. |
| [λ-JEPA, §3 and Appendix B](https://arxiv.org/html/2609.35288v2) | Full spectral anti-collapse regularization is already present. The gap studied here is the loss of its barrier after random compression; the proposed sampler targets the full gradient. |
| [CorInfoMax, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/e4cd50120b6d7e8daff1749d6bbaa889-Paper-Conference.pdf) | Log-determinant regularization with alignment predates this project. |
| [Stochastic Chebyshev Gradient Descent, NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/898aef0932f6aaecda27aba8e9903991-Abstract.html) | Matrix-free stochastic spectral gradients are established, not a new general principle here. |
| [Thermodynamic Linear Algebra, 2024](https://threeplusone.com/pubs/Aifer2024a.pdf) | Explicitly uses stationary stochastic dynamics to estimate matrix inverses. The OU inverse-covariance identity is prior art. |
| [Atchadé, Mazumder, and Chen, 2015](https://arxiv.org/abs/1509.00426) | Estimates inverse-matrix gradients using Gaussian samples and couples sampling estimates to precision-matrix optimization. Generic stochastic logdet optimization is already addressed. |
| [Agoritsas et al., ICML 2023](https://arxiv.org/abs/2301.09428) | Studies Gaussian energy-model gradients, OU sampling, and finite-sampling spectral dynamics. Its restarted-chain, directly parameterized precision dynamics differ from the persistent sampler coupled to our factorized encoder covariance. |

Persistent Gaussian particles also connect to the negative-phase gradient of a
Gaussian energy-based model and persistent contrastive divergence. They should
be credited as such rather than advertised as a new sampling principle.

**The workshop-sized claim is:** random compression can turn a strict
anti-collapse barrier into an objective whose unique optimal Gram matrix loses
factors; persistent precision sampling retains the full spectral gradient, and
the sampler coupled to the factorized linear encoder has explicit anti-collapse
and convergence guarantees, including an unrestricted-matrix theorem under a
sufficient sampler-speed condition.

This is a specific theoretical contribution and algorithm design. The source
review did not locate this complete failure/repair result in the papers above;
it does not establish that no equivalent result exists anywhere. We make no
claim of a new logdet objective, a new Gaussian sampler, or measured superiority
over current image-learning methods.

## Reproduce the mathematical checks

From the repository root, using the existing environment:

```bash
.venv/bin/python SIGReg/theory/check_sliced_barrier.py
.venv/bin/python SIGReg/theory/check_precision_sampler.py
```

The [slicing checks](../theory/sliced_barrier_check.json) compare the exact
log-determinant and inverse-moment formulas with independently sampled frames.
The [sampler checks](../theory/precision_sampler_checks.json) compare the matrix
energy derivative with numerical differentiation and integrate scalar and
noncommuting matrix dynamics. Each output records its source hash. These
validate calculations numerically; the written arguments supply the proofs.
