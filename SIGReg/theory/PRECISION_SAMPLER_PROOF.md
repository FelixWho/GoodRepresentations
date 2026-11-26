# Precision sampling: the gradient identity and coupled learning guarantees

**Research derivation, 2 November 2026.** This is the proof companion to
[the proposed contribution](../docs/PRECISION_SAMPLING.md). The
[sliced-barrier theorem](SLICED_BARRIER_PROOF.md) describes the failure being
addressed. This note specifies the replacement estimator and proves what its
ideal population dynamics can guarantee.

The intuition is that a measuring vector should become stronger along a
direction whose representation variance is shrinking. A Gaussian sampler can
produce exactly the inverse-variance weights required by the full spectral
gradient. The sampler must keep adapting while the representation changes;
the convergence proofs below analyze those two processes together.

There are three distinct claims:

- At equilibrium, the sampler gives the correct full spectral gradient for
  any differentiable encoder, including nonlinear encoders.
- With a diagonal linear encoder, the coupled population dynamics avoid
  collapse and converge for every positive sampler speed.
- With an unrestricted square linear encoder, an explicit sufficient sampler
  speed gives the same conclusion without assuming that the matrices commute.

These last two statements concern continuous time and infinitely many
particles. The finite-particle and discretization errors are stated separately.

## 1. The objective and the exact fixed-encoder identity

Let $z=f_\theta(X)\in\mathbb R^d$ have finite second moments, and let
$\Sigma_\theta=\mathbb E[(z-\mathbb Ez)(z-\mathbb Ez)^\top]\succ0$.
Assume its parameter derivatives exist and can be interchanged with the
expectations used below. The target is the established full spectral penalty

$$
R(\theta)=\frac1{2d}\left[
\mathrm{tr}(\Sigma_\theta)-\log\det\Sigma_\theta-d\right].
$$

An optional mean penalty is a separate term. No Gaussian assumption on the
encoder outputs is needed for the gradient identity.

For a fixed positive-definite covariance $\Sigma$, consider the classical
Ornstein–Uhlenbeck sampler

$$
dv=-\Sigma v\,dt+\sqrt2\,dB_t.
$$

Its stationary distribution is $\mathcal N(0,\Sigma^{-1})$. For example,
its second moment $Q=\mathbb E[vv^\top]$ obeys

$$
\dot Q=2I-\Sigma Q-Q\Sigma,
$$

whose unique stationary solution is $Q=\Sigma^{-1}$. The explicit Gaussian
transition also shows convergence of the distribution to that stationary law.

Let $\widehat\Sigma$ be a differentiable unbiased covariance estimate from
a batch independent of the sampled vector. Holding $v$ fixed during
differentiation gives

$$
\mathbb E_{v,\widehat\Sigma}
\left[\partial_\theta(v^\top\widehat\Sigma v)\right]
=\mathrm{tr}\left(\Sigma_\theta^{-1}
\partial_\theta\Sigma_\theta\right)
=\partial_\theta\log\det\Sigma_\theta.
$$

Thus the detached-vector derivative of

$$
\widehat R_{\mathrm{grad}}
=\frac1{2d}\left[
\mathrm{tr}(\widehat\Sigma)
-\frac1M\sum_{j=1}^{M}v_j^\top\widehat\Sigma v_j\right]
$$

is an unbiased gradient of $R$ when the vectors have the stationary law and
the data batch is independent. Independent particles are useful for variance
reduction, but their marginal stationary law suffices for the expectation.

**This scalar expression is a gradient surrogate, not an estimator of the
objective value.** At equilibrium,
$\mathbb E[v^\top\Sigma v]=d$; its value does not estimate
$\log\det\Sigma$. Do not differentiate through the sampler distribution.

One way to avoid estimating the feature mean is to use independent objects
$X,X'$ and $u=(f_\theta(X)-f_\theta(X'))/\sqrt2$. Then
$\mathbb E[uu^\top]=\Sigma_\theta$. These must be independent objects,
not the correlated views used in the alignment loss. Alternatively, use the
centered sample covariance with denominator $n-1$.

## 2. A concrete matrix-free update

The following is pseudocode. Rows of `V` are persistent, unnormalized measuring
vectors. `encode` returns a batch of representation rows; the alignment loss
uses the usual paired views on the independent training batch.

```python
# V has shape [number_of_particles, representation_dimension].
# Initialize finite vectors, for example independent standard Gaussians.
for training_step in training_steps:
    for sampler_step in range(number_of_sampler_steps):
        with no_grad():
            Z = encode(fresh_sampler_batch())
            Zc = Z - Z.mean(axis=0)
            # Every row receives the product Sigma_hat @ v.
            drift = (V @ Zc.T) @ Zc / (len(Z) - 1)
            V = V - h * drift + sqrt(2 * h) * standard_normal_like(V)

    # Fresh data avoid correlation with the just-updated vectors.
    training_batch = fresh_independent_training_batch()
    Z = encode(training_batch)
    Zc = Z - Z.mean(axis=0)
    covariance_trace = squared_norm(Zc) / (len(Z) - 1)
    projection_energy = squared_norm(Zc @ stop_gradient(V).T)
    projection_energy /= (len(Z) - 1) * len(V)
    surrogate = alignment_loss(training_batch)
    surrogate += beta * (covariance_trace - projection_energy) / (2 * d)
    update_encoder_using_gradient(surrogate)
```

The projection work is $O(ndM)$ and persistent-vector storage is $O(dM)$.
No inverse or full covariance needs to be formed. Individual batches can have
$n<d$, since they supply covariance products rather than an inverse of their
singular sample covariance. The population covariance, or the covariance of a
fixed dataset being targeted, must nevertheless be positive definite. A fixed
dataset with fewer than $d+1$ feature vectors cannot satisfy that condition for
its centered empirical covariance.

Do not normalize the vectors to unit length: their increasing lengths along
weak directions supply the inverse-variance weighting. This update is a
practical approximation to the target gradient. A finite number of Euler
steps on noisy minibatches does not give exact stationary samples.

## 3. The coupled population equations

Use a square linear encoder $W\in\mathbb R^{d\times d}$, whitened inputs,
and alignment cost

$$
\mathcal A(W)=\frac1d\mathrm{tr}(WCW^\top),
\qquad C=C^\top\succ0.
$$

In the paired-view Gaussian model,
$C=\mathrm{diag}((1-\rho_i)/2)$. Define

$$
A=I+\frac{2C}{\beta},\qquad
\Sigma=WW^\top,\qquad Q=\mathbb E[vv^\top].
$$

Here $A$ is a fixed positive-definite matrix; it is not the alignment loss
$\mathcal A$. After rescaling encoder time by $\beta/d$, gradient descent
using the current sampler second moment and a sampler of relative speed
$\kappa>0$ gives

$$
\boxed{\dot W=QW-WA,\qquad
\dot Q=\kappa\left[I-\frac{\Sigma Q+Q\Sigma}{2}\right].}
$$

The second equation comes from
$dv=-(\kappa/2)\Sigma v\,dt+\sqrt\kappa\,dB_t$ with infinitely many
particles. Neither equation assumes instantaneous sampler equilibrium.

If $W$, $A$, and $Q$ start diagonal in the same basis, they stay diagonal.
Writing $s_i=W_{ii}^2$, $q_i=Q_{ii}$, and $a_i=A_{ii}$ gives

$$
\dot s_i=2s_i(q_i-a_i),\qquad
\dot q_i=\kappa(1-s_iq_i).
$$

## 4. Diagonal theorem: every positive sampler speed works

**Theorem.** Fix $a>0$ and $\kappa>0$. For every $s(0)>0$ and
$q(0)\ge0$, the scalar system above has a global solution, remains bounded
away from $s=0$, and converges to $(s,q)=(1/a,a)$.

Define

$$
L(s,q)=as-1-\log(as)+\frac{(q-a)^2}{\kappa}.
$$

The function is nonnegative because $x-1-\log x\ge0$ for $x>0$.
Direct differentiation gives

$$
\begin{aligned}
\dot L
&=2(as-1)(q-a)+2(q-a)(1-sq)\\
&=-2s(q-a)^2\le0.
\end{aligned}
$$

The half-line $q\ge0$ is invariant because $\dot q=\kappa$ at $q=0$.
With $L_0=L(s(0),q(0))$, every trajectory therefore obeys

$$
\boxed{\frac{e^{-1-L_0}}a\le s(t)
\le\frac{2(1+L_0)}a,
\qquad 0\le q(t)\le a+\sqrt{\kappa L_0}.}
$$

For the lower bound, $as-1-\log(as)\le L_0$ implies
$\log(as)\ge-1-L_0$. For the upper bound use
$\log x\le x/2$ when $x\ge2$, and handle $x<2$ directly.
These bounds give global existence in a compact region away from $s=0$.

The zero-dissipation set is $q=a$. The only trajectory staying in that set
also has $\dot q=\kappa(1-as)=0$, hence $s=1/a$. The invariance principle
then proves convergence. Applying this argument independently to every mode
gives

$$
s_i(t)\longrightarrow\frac{\beta}{\beta+2c_i}>0.
$$

The initialization condition matters: if a diagonal encoder gain starts
exactly at zero, its multiplicative gradient dynamics keep it there. Also,
the lower bound can be very small for a slow, poorly initialized sampler.
Convergence and strong conditioning throughout the transient are different
guarantees.

**Corollary: isometric initialization needs no eigenvector information.**
Let $A\succ0$ be arbitrary and initialize
$W(0)=\sqrt{s_0}\,O$ and $Q(0)=q_0I$, where $s_0>0$, $q_0\ge0$, and
$O$ is any orthogonal matrix. Then the full matrix equations converge to
$W^\top W=A^{-1}$ and $Q=\Sigma^{-1}$ for every $\kappa>0$, with a positive
covariance floor obtained by taking the minimum of the scalar bounds. This
is still a population, infinite-particle statement. The initialization does
not require knowing $A$'s eigenvectors.

To see this, write $A=V\,\mathrm{diag}(a_i)V^\top$ and set $U=OV$.
In the fixed bases $\widetilde W=U^\top WV$ and
$\widetilde Q=U^\top QU$, the initial matrices are $\sqrt{s_0}I$ and
$q_0I$. Their equations therefore stay diagonal and reduce exactly to the
scalar systems just proved. Returning to the original bases gives the claim.

## 5. Unrestricted linear theorem: a sufficiently fast sampler works

The next result removes the simultaneous-diagonalization assumption. The
sufficient speed is conservative; it is a proof condition, not a proposed
practical tuning rule.

Assume $W(0)$ is invertible and $Q(0)\succ0$. Define

$$
\begin{aligned}
F(W)&=\mathrm{tr}(AW^\top W)
-\log\det(A^{1/2}W^\top WA^{1/2})-d,\\
H(W,Q)&=\mathrm{tr}(\Sigma Q)-\log\det\Sigma-\log\det Q-d,\\
L(W,Q)&=F(W)+H(W,Q),\qquad L_0=L(W(0),Q(0)).
\end{aligned}
$$

Both $F$ and $H$ are nonnegative sums of $x-1-\log x$ over positive
eigenvalues. The first measures the encoder's departure from the full
spectral optimum; the second measures the sampler's departure from the
current inverse covariance. Set

$$
\ell=e^{-1-L_0},\qquad u=2(1+L_0),\qquad
m=\frac{\ell}{\lambda_{\max}(A)},\qquad
b=\frac{u}{\lambda_{\min}(A)}.
$$

**Theorem.** If

$$
\boxed{\kappa>\frac{2u}{m^2},}
$$

then the coupled matrix system has a global solution and

$$
\boxed{mI\preceq W(t)W(t)^\top\preceq bI\quad\text{for every }t\ge0.}
$$

Furthermore,

$$
W(t)^\top W(t)\longrightarrow A^{-1},\qquad
Q(t)-(W(t)W(t)^\top)^{-1}\longrightarrow0.
$$

There is no assumed common eigenbasis. The input Gram matrix converges to a
unique limit. We do not need to assert convergence to a unique output
orientation of $W$.

### Proof of the matrix theorem

Let

$$
E=Q-\Sigma^{-1},\qquad g=WA-W^{-\top}.
$$

Since $W^{-\top}=\Sigma^{-1}W$, we have $\dot W=-g+EW$. Differentiation
of $F$ gives

$$
\dot F=-2\|g\|_F^2
+2\mathrm{tr}\left[E(WAW^\top-I)\right].
$$

The derivative of $H$ with respect to $\Sigma$ is $E$, while
$\dot\Sigma=Q\Sigma+\Sigma Q-2WAW^\top$. Thus its encoder contribution is

$$
\dot H_{\mathrm{encoder}}
=-2\mathrm{tr}\left[E(WAW^\top-I)\right]
+2\mathrm{tr}(\Sigma E^2).
$$

For its sampler contribution, put $B=\Sigma-Q^{-1}$. Since
$\dot Q=-(\kappa/2)(BQ+QB)$ and $\partial_QH=B$,

$$
\dot H_{\mathrm{sampler}}
=-\kappa\mathrm{tr}(QB^2)
=-\kappa\|\Sigma E Q^{-1/2}\|_F^2.
$$

The last equality follows from $BQ^{1/2}=\Sigma E Q^{-1/2}$. Adding the
three identities cancels the cross term exactly:

$$
\boxed{\dot L=-2\|g\|_F^2+2\mathrm{tr}(\Sigma E^2)
-\kappa\|\Sigma E Q^{-1/2}\|_F^2.}
$$

On the sublevel set $L\le L_0$, the eigenvalues of both
$A^{1/2}W^\top WA^{1/2}$ and $\Sigma^{1/2}Q\Sigma^{1/2}$ lie in
$[\ell,u]$, by the scalar bounds from Section 4. Consequently,

$$
mI\preceq\Sigma\preceq bI,
\qquad \frac\ell bI\preceq Q\preceq\frac umI.
$$

The dissipative term satisfies

$$
\begin{aligned}
\|\Sigma E Q^{-1/2}\|_F^2
&=\mathrm{tr}(Q^{-1}E\Sigma^2E)\\
&\ge\frac1{\lambda_{\max}(Q)}\mathrm{tr}(E\Sigma^2E)\\
&\ge\frac{m}{\lambda_{\max}(Q)}\mathrm{tr}(\Sigma E^2)\\
&\ge\frac{m^2}u\mathrm{tr}(\Sigma E^2).
\end{aligned}
$$

It follows that

$$
\dot L\le-2\|g\|_F^2
-\left(\frac{\kappa m^2}u-2\right)\mathrm{tr}(\Sigma E^2)\le0.
$$

To justify invariance without assuming it, the strict speed inequality also
holds on a slightly larger sublevel $L\le L_0+\varepsilon$, with its
slightly weaker bounds. While a solution stays there its derivative is
nonpositive, so it cannot leave $L\le L_0$. These bounds keep $W$ invertible
and $Q$ positive definite, and give compactness and global existence.

Positive definiteness of $Q$ also follows directly from the covariance
equation: it is a linear matrix equation with positive-definite initial
condition and a positive isotropic forcing term. The sublevel argument
prevents either inverse used in the proof from becoming singular.

The zero-dissipation set has $g=0$ and $E=0$. These equations imply
$W^\top W=A^{-1}$ and $Q=\Sigma^{-1}$; they are equilibria of the coupled
system. The invariance principle therefore gives convergence to this set,
and the displayed Gram and precision-error limits follow.

This theorem can demand an extremely large $\kappa$: its bound depends
exponentially on the initial energy. It proves that finite-rate tracking can
work without commuting matrices. It does not establish the optimal sampler
speed or show that this sufficient condition is necessary.

## 6. What changes with finitely many particles

Even in one scalar mode, $M$ actual particles introduce a stochastic term.
For $q=M^{-1}\sum_{j=1}^M v_j^2$, Itô's formula gives

$$
ds=2s(q-a)\,dt,\qquad
dq=\kappa(1-sq)\,dt+2\sqrt{\frac{\kappa q}{M}}\,dB_t.
$$

For the scalar Lyapunov function from Section 4, the generator is

$$
\boxed{\mathcal G L=-2s(q-a)^2+\frac{4q}{M}.}
$$

The additional positive term means the deterministic monotonicity proof
does not apply pathwise, or automatically in expectation. This is an exact
finite-particle correction, not a finite-particle convergence theorem.
With $M<d$, the instantaneous empirical matrix
$M^{-1}\sum_jv_jv_j^\top$ is singular; the positive-definite population
$Q$ used in Section 5 must not be confused with that empirical matrix.

### A finite-horizon guarantee with actual particles

The scalar system still admits a quantitative probability bound. Fix a time
horizon $T>0$ and an energy threshold $R>L_0$. Define

$$
Q_R=a+\sqrt{\kappa R},\qquad
\Delta=R-L_0-\frac{4Q_RT}{M}.
$$

If $\Delta>0$, then

$$
\boxed{\mathbb P\left[
s(t)\ge\frac{e^{-1-R}}a\text{ for every }0\le t\le T\right]
\ge1-\exp\left[-\frac{M\Delta^2}{32R Q_RT}\right].}
$$

This is a finite-particle, finite-time covariance-floor guarantee for the
scalar continuous-time model using the true population covariance in the
sampler. It does not assume sampler equilibrium. It does not cover Euler
updates, noisy minibatch drift, or an arbitrary nonlinear encoder.

For the proof, stop the process at
$\tau_R=\inf\{t\ge0:L(s(t),q(t))\ge R\}$.
The martingale coefficient in the energy equation is
$4(q-a)\sqrt{q/(\kappa M)}$. Before stopping,
$q\le Q_R$ and $(q-a)^2\le\kappa R$, so the positive drift is at most
$4Q_R/M$ and the quadratic-variation rate is at most $16RQ_R/M$.
If $\tau_R\le T$, the stopped martingale must therefore reach at least
$\Delta$. The exponential inequality for continuous martingales bounds
that probability by $\exp[-M\Delta^2/(32RQ_RT)]$. On the complementary
event, the scalar energy bound gives the stated floor throughout the interval.

There is no hidden finite-time explosion in this argument. In the underlying
particle system, $s+(2/\kappa)q$ has generator $2-2as\le2$ and controls
the squared encoder gain and all particle squares. Localization therefore
gives global existence; the encoder gain remains positive at every finite
time. The probability bound is stronger because it controls how close that
gain gets to zero. It makes no claim of infinite-time convergence with a
fixed finite number of particles.

## 7. Sampler lag and discretization have explicit biases

For a frozen covariance and the sampler from Section 1,

$$
Q(t)-\Sigma^{-1}
=e^{-\Sigma t}\left(Q(0)-\Sigma^{-1}\right)e^{-\Sigma t}.
$$

In particular, the operator-norm error obeys

$$
\|Q(t)-\Sigma^{-1}\|_{\mathrm{op}}
\le e^{-2\lambda_{\min}(\Sigma)t}
\|Q(0)-\Sigma^{-1}\|_{\mathrm{op}}.
$$

Small eigenvalues therefore slow equilibration. At a changing encoder the
gradient error in a parameter coordinate is exactly
$-(\beta/(2d))\mathrm{tr}[(Q-\Sigma^{-1})\partial_\theta\Sigma]$.
Stationarity by itself cannot establish that this error stays controlled;
that is why Sections 4 and 5 analyze the coupled dynamics.

There is also a useful conditional bound for a moving covariance, including
one produced by a nonlinear encoder. Suppose
$\Sigma(t)\succeq\mu I$ and $\|\dot\Sigma(t)\|_{\mathrm{op}}\le v$
for all times in question, where $\mu>0$. For the speed-$\kappa$ sampler
of Section 3, the precision error obeys

$$
\dot E=-\frac\kappa2(\Sigma E+E\Sigma)
+\Sigma^{-1}\dot\Sigma\Sigma^{-1}.
$$

If $\Phi(t,s)$ solves
$\partial_t\Phi(t,s)=-(\kappa/2)\Sigma(t)\Phi(t,s)$ with
$\Phi(s,s)=I$, then
$\|\Phi(t,s)\|_{\mathrm{op}}\le e^{-\kappa\mu(t-s)/2}$.
Variation of constants therefore gives

$$
\boxed{\|E(t)\|_{\mathrm{op}}
\le e^{-\kappa\mu t}\|E(0)\|_{\mathrm{op}}
+\frac{v}{\kappa\mu^3}(1-e^{-\kappa\mu t}).}
$$

This calculation allows noncommuting covariances at different times. It
quantifies tracking error **assuming** a positive covariance floor and a
bounded drift; it does not prove that arbitrary nonlinear training maintains
those assumptions. In particular, its deterioration as $\mu$ shrinks must
not be hidden in a claim of uniform sampler accuracy near collapse.

Even with an exact frozen covariance, scalar Euler updates
$v_{t+1}=(1-hs)v_t+\sqrt{2h}\,\xi_t$ have stationary second moment

$$
q_h=\frac1{s-hs^2/2},\qquad 0<h<2/s,
$$

instead of $1/s$. For independent unbiased random scalar covariance
estimates $\widehat s_t$, independent of the current particle, the stationary
second-moment equation instead gives

$$
q_h=\frac1{s-(h/2)\mathbb E[\widehat s^2]},
\qquad 0<h<\frac{2s}{\mathbb E[\widehat s^2]}.
$$

For example, a single Gaussian feature outer product has
$\mathbb E[\widehat s^2]=3s^2$, so its value is
$1/(s-3hs^2/2)$ and the stability interval is $0<h<2/(3s)$.
These formulas follow by expanding the squared Euler update and taking
expectations. They exhibit both time-discretization and covariance-noise bias.
They do not model all effects of a changing encoder or data reuse.

### Rank-deficient minibatches are not free

A centered batch of size $n\le d$ has covariance rank at most $n-1<d$.
If the same batch is reused indefinitely, a unit vector $a$ in its nullspace
satisfies

$$
a^\top v_{t+1}=a^\top v_t+\sqrt{2h}\,a^\top\xi_t.
$$

Its second moment grows by $2h$ per update. There is no finite stationary
second moment in this direction. The absence of a matrix inverse in the code
does not remove this problem.

With fresh independent batches at a frozen encoder, the damping subspaces can
change. Unbiased covariance products then satisfy
$\mathbb E[\widehat\Sigma_t v_t\mid v_t]=\Sigma v_t$.
This establishes the correct mean drift, but it does not establish the correct
stationary second moment: products of noisy updates introduce an additional
second-order term.

Here is an exact calculation of that term. Assume independent Gaussian
representations with population covariance $sI_d$, where $s>0$, and let each
step use a fresh batch of size $n\ge2$, independent of the current particle.
Use the unbiased centered covariance and write $\nu=n-1$. The batch covariance
has the same distribution as

$$
\widehat\Sigma=\frac{s}{\nu}\sum_{j=1}^{\nu}g_jg_j^\top,
\qquad g_j\sim\mathcal N(0,I_d)\text{ independently}.
$$

For any fixed symmetric matrix $Q$, expansion of the sum and Gaussian fourth
moments give

$$
\mathbb E[\widehat\Sigma Q\widehat\Sigma]
=s^2\left[\left(1+\frac1\nu\right)Q
+\frac{\mathrm{tr}(Q)}\nu I_d\right].
$$

Indeed, unequal sample indices contribute $Q$, while equal indices contribute
$2Q+\mathrm{tr}(Q)I_d$. Counting the two kinds of terms proves the formula.
Thus the sampler second moment $Q_t=\mathbb E[v_tv_t^\top]$ obeys

$$
Q_{t+1}=\left[1-2hs+h^2s^2\left(1+\frac1\nu\right)\right]Q_t
+\frac{h^2s^2}{\nu}\mathrm{tr}(Q_t)I_d+2hI_d.
$$

In particular, its average second moment $q_t=\mathrm{tr}(Q_t)/d$ satisfies

$$
q_{t+1}=\left[1-2hs+h^2s^2\left(1+\frac{d+1}\nu\right)\right]q_t+2h.
$$

It has a finite stationary value if and only if

$$
\boxed{0<h<\frac{2(n-1)}{s(n+d)},\qquad
q_h=\frac1{s-\frac{hs^2}{2}\left(1+\frac{d+1}{n-1}\right)}.}
$$

Within that interval the traceless component of $Q_t$ also decays, so the
limiting second-moment matrix is $q_hI_d$. This is a second-moment statement;
it does not assert that the finite-step invariant distribution is Gaussian.
At or above the boundary, the average second moment diverges because its
recursion coefficient is at least one and the additive forcing is positive.

For $s=1$, $d=4096$, and $n=32$, the strict upper step-size bound is
$0.0150194$. Even the stable choice $h=0.01$ gives stationary variance
$q_h=2.99228$ per measuring-vector coordinate instead of the intended $1$.
These are analytic sampler variances and step sizes, not downstream MSEs.

This calculation identifies a dimension-dependent limitation of the proposed
Euler/minibatch implementation even before the encoder moves. To make the
relative variance inflation at most $\varepsilon>0$, it requires

$$
h\le\frac{2\varepsilon(n-1)}{(1+\varepsilon)s(n+d)}.
$$

Fresh batches therefore resolve the fixed-nullspace obstruction only under
appropriate coverage and stability conditions. They do not make noisy small
batches equivalent to the full-covariance sampler, and the population
convergence theorems above do not supply a finite-minibatch training guarantee.

## 8. Prior art and the exact scope of the contribution

The full trace–logdet objective is established, including in
[lambda-JEPA](https://arxiv.org/html/2609.35288v2). Gaussian inverse estimation
through stochastic dynamics is also established; see
[Thermodynamic Linear Algebra, 2024](https://www.nature.com/articles/s44335-024-00014-0).
General matrix-free stochastic spectral gradients already appear in
[Han, Avron, and Shin, NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/898aef0932f6aaecda27aba8e9903991-Paper.pdf).
Keeping samples across parameter updates is related to
[persistent contrastive divergence, ICML 2008](https://doi.org/10.1145/1390156.1390290).

Two closer precedents deserve explicit comparison.
[Atchadé, Mazumder, and Chen, 2015](https://arxiv.org/abs/1509.00426) already
estimate inverse matrices using Gaussian samples inside an optimization
algorithm. Their Algorithm 3 couples optimization with an averaged inverse
estimate using fresh Gaussian samples. Their parameter is a precision matrix;
the encoder factorization and coupled OU dynamics analyzed here are different.
[Agoritsas and colleagues, ICML 2023](https://proceedings.mlr.press/v202/agoritsas23a.html)
analyze the effect of non-equilibrated sampling on energy-model learning,
including a solvable Gaussian model. Their restarted short-chain setting
reinforces the need to analyze sampling and learning together. The general
idea that sampler lag changes spectral learning dynamics is therefore prior
art, too.

The Gaussian connection can be checked directly: a density proportional to
$\exp(-v^\top\Sigma v/2)$ has log partition function
$\mathrm{constant}-(1/2)\log\det\Sigma$. Its partition-function gradient is
the corresponding expected quadratic energy derivative. Thus the detached
Gaussian-sample identity is not a new sampling principle.

The candidate contribution is the combination of a sharp selective-collapse
theorem for random compression, an estimator that retains the full spectral
gradient, and the coupled encoder–sampler stability analysis above. Novelty of
that complete result needs broader literature review. The results do not
claim finite-particle SGD convergence, superiority on image benchmarks, or
preservation of every latent factor by arbitrary nonlinear encoders.

For nonlinear encoders, the stationary gradient identity is exact but the
geometric guarantee concerns covariance. The folding examples in
[the earlier note](GAUSSIAN_FOLDING_DRAFT.md) show why full covariance rank
alone is not a semantic-information guarantee.

## 9. Reproducible checks

[The numerical check script](check_precision_sampler.py) independently checks
the matrix energy derivative by central differences and integrates scalar and
noncommuting matrix examples. [Its saved output](precision_sampler_checks.json)
defines every reported metric, including covariance eigenvalues, dimensionless
energy, and Frobenius error of the input Gram matrix. These are algebra and ODE
checks, not image-training experiments, prediction MSE, or proofs of the
discrete algorithm.
