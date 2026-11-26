# Where SIGReg can fail

**Training with SIGReg can reward a model for discarding information that both
views contain.** We have proved this in a controlled mathematical model and
observed strong suppression in repeated experiments.

This document explains the original findings first, then gives their proofs. That setting
uses synthetic numerical data and a linear encoder: a model that mixes inputs
using learned weights. The photo analogy below explains the idea; we have not
established these results for neural networks trained on photographs.

**Update, 1 November 2026:** the [nonlinear and downstream study](NONLINEAR_AND_DOWNSTREAM.md)
adds experiments with CNNs on rendered images and measures prediction costs.
It separates the practical difficulty of decoding weak signals from proof that
all information has been erased. The theorems below still concern linear encoders.

**Update, 2 November 2026:** [the theoretical follow-up](THEORY_RESEARCH_DIRECTIONS.md)
adds separate nonlinear counterexamples and proofs, including information loss
despite exact Gaussian output geometry. It also proposes remedies with stated
assumptions and identifies substantial prior art.

The [chosen proposal](PRECISION_SAMPLING.md) now focuses on random projections
hiding missing dimensions. It adds a sharp result for sliced spectral barriers
and specifies an adaptive sampling algorithm. The folding example in the earlier
follow-up is not a task failure when the augmentation intentionally removes the
erased feature.

**Direct nonlinear extension:** a [new proof for the actual SIGReg objective](../theory/NONLINEAR_SIGREG_COLLAPSE.md)
shows that every optimum in a broad Lipschitz encoder class removes the weaker
factors under a separate sufficient condition. Unlike the linear theorem,
its nonlinear conclusion concerns factor dependence and intrinsic dimension;
the output covariance can still have full rank.

[Plain-language explanation](#what-goes-wrong) · [Experiments](#what-the-experiments-show) · [Proofs](#proofs) · [Scope](#what-remains-open)

## What goes wrong

Imagine learning from two blurry photographs of the same object. Some clues are
clear in both photographs; others are harder to see consistently. We want the
model to retain what the photographs have in common.

A **representation** is the list of numbers the model uses to describe an input.
Training applies two pressures:

- **Agreement:** make the two views' representations similar.
- **Variation:** keep representations from becoming identical for every input.
  SIGReg supplies this pressure by encouraging a particular spread and shape.

Its target is a Gaussian cloud: one-dimensional measurements should follow a
bell curve with the same spread in every direction.

The question is whether these pressures preserve the shared clues.

### 1. Forgetting a shared clue can improve the training score

A clue that varies more between views makes agreement harder. One way to improve
agreement is to stop representing it. SIGReg discourages the resulting loss of
variation, but we found settings where its penalty is too weak.

Our main theorem says that **every best-scoring encoder completely discards the
less-consistent group of shared factors** under a stated condition. The encoder
has enough capacity to retain those factors. The training score rewards removing
them.

In one certified example, there are 4,096 input factors, split into two equal
groups. Their cross-view correlations are 0.6 and 0.2: both groups contain shared
information. With batch size 256 and regularization weight 0.05, every optimum
discards the weaker group of 2,048 factors. It can discard additional directions;
the theorem guarantees rank **at most** 2,048.

This is genuine information loss at those mathematical optima. Predicting a
discarded latent factor from the representation has a best possible **mean
squared error (MSE) of 1**, compared with **0.8** when using its original noisy
input. Each latent factor has variance 1, so MSE 1 is the error of always
predicting its mean. These are theoretical prediction errors, not training losses.

See [the collapse proof](#3-why-every-optimum-can-discard-shared-factors) and
[the information-loss calculation](#5-why-exact-removal-destroys-information).

### 2. Random measurements can hide missing dimensions

Picture representations as a cloud of points. A cloud with variation in every
direction fills its available space. A collapsed cloud is flat in some directions.

SIGReg checks the cloud through many randomly chosen one-dimensional measurements.
The cloud can become flatter in some directions and wider in others. These
changes partly cancel in typical measurements.

We constructed a Gaussian cloud that has lost half its dimensions but retains
the same total variance as the target. As dimension grows, typical random
measurements have variance increasingly close to the target value. The checks
still detect a difference, but their average penalty can be too small to prevent
the shortcut.

**More uniform random measurements estimate that weak average penalty more
accurately; they do not make the average penalty stronger.** Our theorem already
averages over all directions. The failure does not require unlucky sampling.

See [the random-projection calculation](#2-why-random-projections-can-hide-collapse).

### 3. More training can reinforce the suppression

We started some runs with a representation that already retained both factor
groups. Continued random-slice training suppressed the weaker group while
improving the training score. The model began with the factors and learned to
suppress them.

The behavior also persisted across different initializations, coordinate
rotations, optimizers, training durations, and numbers of projection directions.
This supports the objective-based explanation above. It does not prove that
every training run reaches a global optimum.

### 4. Batch size affects both protection and the preferred scale

A **batch** is the group of examples used for one training update. In the
implementation studied here, batch size changes the strength of the regularizer
relative to agreement pressure. Increasing representation size without adjusting
the setup can make weak factors easier to discard. Sufficiently larger batches
or stronger regularization restored substantial retention in our experiments.

There is also a smaller, separate effect: the average finite-batch regularizer
slightly prefers a narrower cloud than its intended target. At batch size 256,
its preferred isotropic variance is approximately 0.99220 instead of 1, even
without agreement pressure. Variance measures squared spread; it is not MSE.

This bias is systematic. Averaging over more batches of the same size does not
remove it. It is not, by itself, an explanation for losing half the dimensions.

See [the finite-batch calculation](#1-the-implemented-score-has-a-finite-batch-bias)
and [the restricted batch-size boundary](#6-how-the-batch-to-dimension-ratio-enters).

## What the experiments show

The campaign contains **140 training runs and 1,584,000 optimizer steps**. In the
main experiment, 128 factors form two equal groups with correlations 0.6 and 0.2.
Batch size is 32 and regularization weight is 0.05.

| Metric: mean over ten paired training seeds | Uniform random directions | Spectral control |
|---|---:|---:|
| Weaker-factor retained variance | 0.00528 | 0.48578 |
| Weaker / stronger retained-variance ratio | 0.00413 | 0.75392 |
| Expected random-slice training objective | 0.21339 | 0.26085 |

**Retained variance** measures average squared encoder gain on unit-variance
input factors. A value of 1 is the baseline for an orthogonal encoder; near zero
means suppression. The ratio is dimensionless. Neither measure is a prediction
error.

The **objective** combines agreement error and the Gaussianity penalty; lower is
better under that training rule. It is not plain MSE or MAE. In every main seed
pair, the random-slice objective favors the more suppressed representation.

The **spectral control** applies the same scalar regularization statistic along
the cloud's covariance eigenvectors. It uses the known population covariance,
which would not be available in ordinary training. It helps isolate the role of
direction choice; it is not yet a practical replacement method.

The proof's 4,096-dimensional example and these 128-dimensional experiments are
separate evidence. The main empirical setting does not satisfy our conservative
sufficient condition for the theorem. A separate batch-size-8 experiment does.

**The experiments show near-collapse; the theorem establishes exact removal.**
Tiny nonzero signals can remain recoverable by a perfect noiseless decoder. Small
empirical variances alone do not prove complete information loss.

The [empirical report](../EMPIRICAL_REPORT.md) contains seed variation, independent
evaluation, warm-start results, controls, and optimization gaps. The
[metric guide](METRICS.md) defines every reported quantity.

## Proofs

This section is self-contained. It restates the arguments in the
[original proof note](../theory/main.tex), with the same model and normalization.
These are mathematical derivations, not a claim of novelty over prior work.

### Setup

There are $d$ independent, unit-variance latent factors. Two noisy views of each
object are generated by

$$
X_i^{(v)}=\sqrt{\rho_i}S_i+\sqrt{1-\rho_i}\varepsilon_i^{(v)},
\qquad v\in\{1,2\},
$$

where $S,\varepsilon^{(1)},\varepsilon^{(2)}$ are independent standard Gaussian
vectors. The first $r$ factors have correlation $\rho_g$ and the rest have
correlation $\rho_b$, with $0<\rho_b<\rho_g<1$. Both groups carry shared signal.
The subscripts match the code: they mean stronger and weaker correlation, not
useful and useless.

The encoder is $Z=WX$, with every entry of $W\in\mathbb{R}^{d\times d}$ free.
There is no rank or total-variance constraint. Each input view has covariance
$I_d$, so the output covariance is $WW^\top$.

Write

$$
c_g=\frac{1-\rho_g}{2},\quad c_b=\frac{1-\rho_b}{2},\quad
\alpha=\frac rd,\quad \beta=\frac{\lambda}{1-\lambda},
\qquad 0<\lambda<1.
$$

Let $C$ be diagonal with $r$ entries $c_g$ and $d-r$ entries $c_b$. The expected
agreement loss is

$$
A(W)=\frac{1}{4d}\mathbb{E}\|WX^{(1)}-WX^{(2)}\|^2
=\frac1d\mathrm{tr}(WCW^\top).
$$

This is one quarter of the view-to-view representation MSE, averaged over objects
and output coordinates. For $N\ge2$ independent objects per view, define

$$
G_N(v)=\sum_\ell w_\ell\left[
N\left(e^{-vt_\ell^2/2}-e^{-t_\ell^2/2}\right)^2+1-e^{-vt_\ell^2}
\right].
$$

This is the expected implemented Epps–Pulley score of a centered Gaussian
projection with variance $v$. To specify the implementation exactly, let
$h=3/16$, $t_\ell=h\ell$ for $\ell=0,\ldots,16$, and

$$
w_\ell=h e^{-t_\ell^2/2}
\begin{cases}
1,&\ell=0\text{ or }16,\\
2,&1\le\ell\le15.
\end{cases}
$$

The full objective is

$$
J(W)=A(W)+\beta\,\mathbb{E}_a G_N(a^\top WW^\top a),
\qquad a\sim\mathrm{Unif}(S^{d-1}).
$$

Here $S^{d-1}$ is the unit sphere. This objective averages exactly over both
minibatch randomness and directions, while retaining finite batch size $N$.
The per-view scores are averaged; paired views are not treated as independent
objects. Dividing the original weighted loss by $1-\lambda$ gives this
normalization without changing its minimizers.

### 1. The implemented score has a finite-batch bias

**Idea.** A squared noisy estimate contains both the true squared discrepancy
and the estimate's variance. That extra variance depends on the representation.

For independent $Y_j\sim\mathcal{N}(0,v)$, define the empirical characteristic
function $\widehat\phi(t)=N^{-1}\sum_j e^{itY_j}$. Its mean is
$\phi_v(t)=e^{-vt^2/2}$. Since $|e^{itY_j}|=1$,

$$
\mathbb{E}|\widehat\phi(t)-\phi_1(t)|^2
=|\phi_v(t)-\phi_1(t)|^2+\frac{1-|\phi_v(t)|^2}{N}.
$$

Multiplying by $N$ and summing over the frequency weights gives $G_N(v)$ above.
Equivalently, $G_N(v)=ND(v)+B(v)$, where

$$
\begin{aligned}
D(v)&=\sum_\ell w_\ell
\left(e^{-vt_\ell^2/2}-e^{-t_\ell^2/2}\right)^2,
\\
B(v)&=\sum_\ell w_\ell(1-e^{-vt_\ell^2}).
\end{aligned}
$$

Within centered Gaussians, $D$ is uniquely minimized at $v=1$. However,

$$
G_N'(1)=\sum_\ell w_\ell t_\ell^2e^{-t_\ell^2}>0.
$$

Thus decreasing variance slightly below one improves the expected finite-batch
score. Numerical minimization gives $v\approx0.99220224$ at $N=256$.

### 2. Why random projections can hide collapse

**Idea.** Random directions mix missing and enlarged dimensions together.

Let $\Sigma$ be positive semidefinite with $\mathrm{tr}\,\Sigma=d$. Uniform
sphere moments are

$$
\mathbb{E}[a_i^2]=\frac1d,\qquad
\mathbb{E}[a_i^4]=\frac{3}{d(d+2)},\qquad
\mathbb{E}[a_i^2a_j^2]=\frac{1}{d(d+2)}\quad(i\ne j).
$$

Diagonalizing $\Sigma$ and expanding the square therefore gives

$$
\mathbb{E}[a^\top\Sigma a]=1,\qquad
\mathbb{E}[(a^\top\Sigma a-1)^2]
=\frac{2}{d(d+2)}\|\Sigma-I_d\|_F^2.
$$

For even $d$, take $\Sigma=2P$, where $P$ projects onto $d/2$ dimensions. Half
the eigenvalues are zero and half are two, so $\|\Sigma-I_d\|_F^2=d$. Hence

$$
\mathbb{E}[(a^\top\Sigma a-1)^2]=\frac{2}{d+2}\longrightarrow0.
$$

We can also quantify the penalty. Define

$$
C_{\mathrm{quad}}=\frac12\sum_\ell w_\ell t_\ell^4e^{-t_\ell^2}
\approx0.2411842341.
$$

For this half-rank example, $v=a^\top\Sigma a=2p$ with
$p\sim\mathrm{Beta}(d/4,d/4)$. The distribution of $v-1$ is symmetric, its
second moment is $2/(d+2)$, and its fourth moment is
$12/[(d+2)(d+6)]$. Taylor expansion about 1, using
$G_N''(1)=(N-2)C_{\mathrm{quad}}$ and fourth derivatives bounded by a constant
times $N$ on $[0,2]$, gives

$$
\mathbb{E}G_N(v)-G_N(1)
=\frac{C_{\mathrm{quad}}(N-2)}{d+2}+O\left(\frac{N}{d^2}\right).
$$

The penalty can vanish as dimension outgrows batch size. This calculation alone
does not prove that training selects collapse; the next theorem does.

### 3. Why every optimum can discard shared factors

**Idea.** Transfer a little variance from a weaker factor to a stronger one.
Agreement improves. Under the condition below, the random-slice penalty cannot
increase enough to cancel that improvement.

Define the finite constants

$$
\begin{gathered}
Q_4=\sum_\ell w_\ell t_\ell^4,\quad H_N=(N-1)Q_4,\quad B_0=G_N(1),\\
\bar c=\alpha c_g+(1-\alpha)c_b,\qquad
K=\frac{\bar c+\beta B_0}{c_g}.
\end{gathered}
$$

**Theorem.** A global minimizer exists. If

$$
d+2>\frac{2\beta H_NK}{\alpha(c_b-c_g)},
$$

then every global minimizer $W_*$ satisfies $W_*e_i=0$ for all $i>r$, where
$e_i$ is input coordinate $i$. In particular, its rank is at most $r$.
If also $c_g+\beta G_N'(0)<0$, no minimizer is the zero matrix.

**Step 1: bound the total variance.** The regularizer is nonnegative and
continuous, and $J(W)\ge c_g\|W\|_F^2/d$. Thus the loss tends to infinity as
$\|W\|_F$ grows, so it attains a minimum. Comparing a minimizer with $W=I_d$
gives $\|W_*\|_F^2\le Kd$.

**Step 2: bound the regularizer's sensitivity.** For a spectrum $s$, write

$$
R(s)=\mathbb{E}_aG_N\left(\sum_k s_ka_k^2\right),\qquad
g_i=\frac{\partial R}{\partial s_i}.
$$

Differentiating $G_N$ twice gives, for $v\ge0$,

$$
G_N''(v)=\sum_\ell w_\ell t_\ell^4
\left[(N-1)e^{-vt_\ell^2}-\frac N2e^{-(v+1)t_\ell^2/2}\right]
\le H_N.
$$

For $s_i\ge s_j$, set $\delta=s_i-s_j$, $\Delta=a_i^2-a_j^2$, and
$V=\sum_k s_ka_k^2$. Let $V'$ exchange $a_i$ and $a_j$. Symmetry and the
fundamental theorem of calculus give

$$
\begin{aligned}
g_i-g_j
&=\frac12\mathbb{E}\left[\Delta\bigl(G_N'(V)-G_N'(V')\bigr)\right]\\
&=\frac{\delta}{2}\mathbb{E}\left[
\Delta^2\int_0^1G_N''(V'+u(V-V'))\,du\right]
\\
&\le\frac{2H_N}{d(d+2)}(s_i-s_j).
\end{aligned}
$$

Here $\mathbb{E}\Delta^2=4/[d(d+2)]$. All intermediate variances are
nonnegative. Bounded derivatives justify differentiation under the expectation.
This uses an upper curvature bound, not an assumption of convexity.

**Step 3: orient the encoder optimally.** Let $M=W^\top W$, with eigenvalues
$s_1\ge\cdots\ge s_d\ge0$. These are also the eigenvalues of $WW^\top$, so
the regularizer depends only on this spectrum. Let $P_g$ project onto the first
$r$ input coordinates. Then

$$
\begin{aligned}
\mathrm{tr}(CM)
&=c_b\mathrm{tr}\,M-(c_b-c_g)\mathrm{tr}(P_gM)\\
&\ge c_g\sum_{i\le r}s_i+c_b\sum_{i>r}s_i.
\end{aligned}
$$

The inequality uses $\mathrm{tr}(P_gM)\le\sum_{i\le r}s_i$. Equality is
attained by placing the leading eigenvectors in the stronger input subspace.
Every global minimizer must attain this orientation minimum; otherwise a right
rotation of $W$ would improve its loss without changing the regularizer.

**Step 4: rule out positive variance beyond the first group.** Suppose a
minimizing spectrum has $s_{r+1}>0$. In an optimally oriented diagonal
representative, increase $s_r$ by $\epsilon$ and decrease $s_{r+1}$ by
$\epsilon$, for $0<\epsilon<s_{r+1}$. The loss's right derivative is at most

$$
\begin{aligned}
&-\frac{c_b-c_g}{d}+\beta(g_r-g_{r+1})\\
&\quad\le-\frac{c_b-c_g}{d}
+\frac{2\beta H_N}{d(d+2)}(s_r-s_{r+1})
\\
&\quad\le-\frac{c_b-c_g}{d}+\frac{2\beta H_NK}{\alpha d(d+2)}<0.
\end{aligned}
$$

The last bound uses $rs_r\le\sum_i s_i\le Kd$. This contradicts minimality,
so the rank is at most $r$. Repeated eigenvalues cause no problem: the
perturbation is in a fixed input basis, and sorted order is not a constraint
on the encoder.

**Step 5: identify which factors disappear.** Write $P_b=I_d-P_g$. Since the
rank is at most $r$, the best orientation cost is $c_g\mathrm{tr}\,M$.
Equality for any original minimizer implies

$$
\begin{aligned}
0&=\mathrm{tr}(CM)-c_g\mathrm{tr}\,M\\
&=(c_b-c_g)\mathrm{tr}(P_bM)\\
&=(c_b-c_g)\|WP_b\|_F^2.
\end{aligned}
$$

Thus $WP_b=0$: every weaker factor is annihilated. Finally, at the zero encoder,
introducing a stronger squared singular value $\epsilon$ has right derivative
$(c_g+\beta G_N'(0))/d$. If negative, the zero encoder cannot minimize the loss.
This proves the theorem.

For fixed correlations, group fraction, and regularization weight, $K$ and $Q_4$
are independent of $N,d$. The sufficient collapse condition therefore eventually
holds when $N/d\to0$.

### 4. A matched spectral control avoids exact rank collapse

**Idea.** Apply the same scalar test directly to each covariance eigenvalue.
Increasing a missing variance then receives a direct regularization benefit.

Define

$$
J_{\mathrm{spectral}}(W)=A(W)+\frac{\beta}{d}\sum_{i=1}^dG_N(s_i).
$$

**Theorem.** If $c_b+\beta G_N'(0)<0$, every global minimizer of this objective
has rank $d$.

**Proof.** Existence follows from the same growth bound as above. If a minimizer
has a zero eigenvalue, take an optimally oriented diagonal representative and
increase that variance. Its one-sided derivative is

$$
\frac{c_i+\beta G_N'(0)}{d}
\le\frac{c_b+\beta G_N'(0)}{d}<0,
$$

contradicting minimality. Therefore no eigenvalue is zero.

For $d=4096$, $r=2048$, $N=256$, $\rho_g=0.6$, $\rho_b=0.2$, and
$\lambda=0.05$, the two conditions evaluate to

$$
4098>3191.407874,\qquad c_b+\beta G_N'(0)=-20.302843<0.
$$

Thus every random-slice optimum discards the weaker group, while every spectral
optimum is full rank. These are theorem checks, not training measurements.
The [numerical audit](evidence/audit.json) records their constants.

This control uses the population covariance. A centered minibatch covariance
has rank at most $N-1$, so substituting it would require a separate analysis.

### 5. Why exact removal destroys information

**Idea.** Once an independent factor's input coordinate is removed, the remaining
coordinates contain no clues about that factor.

For $i>r$, the collapse theorem gives $W_*e_i=0$. The representation therefore
depends only on input coordinates independent of $S_i$. Consequently

$$
\mathbb{E}[S_i\mid W_*X^{(v)}]=0,
\qquad
\min_f\mathbb{E}\left[(S_i-f(W_*X^{(v)}))^2\right]=1.
$$

Before encoding, Gaussian conditioning gives

$$
\mathbb{E}[S_i\mid X_i^{(v)}]=\sqrt{\rho_b}X_i^{(v)},
\qquad
\min_f\mathbb{E}\left[(S_i-f(X_i^{(v)}))^2\right]=1-\rho_b.
$$

The minima range over all measurable predictors. These quantities are
prediction MSEs for a unit-variance latent factor. At $\rho_b=0.2$, the error
increases from 0.8 to 1. This argument requires exact annihilation and does not
apply merely because a trained encoder has tiny nonzero singular values.

### 6. How the batch-to-dimension ratio enters

**Idea.** In a simpler family of encoders, agreement favors unequal treatment of
the groups, while random-slice regularization penalizes that imbalance with a
strength proportional to batch size divided by dimension.

This result is restricted to optimally oriented encoders with one retained
variance $s_g$ for every stronger factor and one $s_b$ for every weaker factor.
It does not establish that all unrestricted optima have this form.

Fix $\alpha$, the correlations, and $\beta$. Let $d\to\infty$ with
$r/d=\alpha$ and $N/d\to\kappa\in(0,\infty)$. Define

$$
\kappa_c=\frac{\alpha(c_b-c_g)}{2\beta C_{\mathrm{quad}}}.
$$

**Claim.** At every global optimum within this two-variance family, the weaker
variance converges to

$$
s_b^\infty=\max\left\{0,1-\frac{\kappa_c}{\kappa}\right\}.
$$

**Proof.** Let $m=\alpha s_g+(1-\alpha)s_b$ be average variance and
$\delta=s_g-s_b$ the imbalance. A random projected variance is

$$
v=m+\delta(p-\alpha),\qquad
p\sim\mathrm{Beta}(r/2,(d-r)/2).
$$

Comparison with the identity encoder bounds $m\le K$ at all minima, hence bounds
both group variances. It also bounds $N\mathbb{E}D(v)$. Since $p\to\alpha$
in probability and $N\to\infty$, any subsequential limit must satisfy $D(m)=0$.
Thus $m\to1$.

Using $\mathbb{E}p=\alpha$ and
$\mathbb{E}(p-\alpha)^2=2\alpha(1-\alpha)/(d+2)$, Taylor expansion gives,
uniformly on the bounded set of variances,

$$
\mathbb{E}G_N(v)=ND(m)+B(m)
+\frac{N\alpha(1-\alpha)}{d+2}D''(m)\delta^2+o(1).
$$

The remainder vanishes because the third absolute central moment of $p$ is
$O(d^{-3/2})$, the relevant derivatives are bounded, and $N=O(d)$.
Since $D''(1)=C_{\mathrm{quad}}$ and $ND(m)\ge0$, the limiting objective is
bounded below by

$$
L(\delta)=\bar c-\alpha(1-\alpha)(c_b-c_g)\delta
+\beta B_0+\beta\kappa C_{\mathrm{quad}}\alpha(1-\alpha)\delta^2.
$$

For each feasible limiting $\delta\in[-1/(1-\alpha),1/\alpha]$, setting
$m=1$ at every dimension attains this bound in the limit. Every subsequential
limit of minima must therefore minimize this strictly convex quadratic.
Its unique minimizer is

$$
\delta_*=\min\left\{\frac1\alpha,
\frac{c_b-c_g}{2\beta\kappa C_{\mathrm{quad}}}\right\}.
$$

Substituting $s_b=m-\alpha\delta$ and $m\to1$ proves the claim.

For equal group sizes, correlations 0.6 and 0.2, and weight 0.05,
$\kappa_c\approx3.93890$. This is a sharp limiting boundary **within this
family**, not a universal minimum batch size or a sharp unrestricted theorem.

## What remains open

The proofs establish exact collapse under sufficient conditions in the specified
linear Gaussian model. The experiments establish repeated selective near-collapse
and show that the random-slice score favors it in the principal failure regime.
Some controls also show optimization gaps, so objective preference does not
explain every irregularity in a trained spectrum.

We now have [controlled nonlinear-image evidence and measured downstream costs](NONLINEAR_AND_DOWNSTREAM.md).
Whitening removes the noiseless decoding gap in the linear checkpoints, while
the image encoders retain a gap under the tested probes. Larger nonlinear
probes recover additional signal, so those errors do not prove complete erasure.
Natural-image validation, nonlinear global guarantees, and a generally reliable
adaptive sampler remain open. These findings also do not
establish novelty over the literature; the [paper guide](../../papers/README.md)
provides that background.
