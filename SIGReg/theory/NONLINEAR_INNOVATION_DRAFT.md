# Nonlinear factor omission and conditional innovation

Research derivation, 2 November 2026. These are population statements under
explicit assumptions, not claims about the completed CNN experiments.
Novelty is **not established**: the closest prior work is listed at the end.

## 1. A sharp failure despite perfect covariance

Let $(X,Y)\in\mathbb R^{2d}$ be **jointly Gaussian**, with standard Gaussian
marginals and cross-covariance
$\mathbb E[XY^\top]=\mathrm{diag}(\rho_1,\ldots,\rho_d)$, where
$1>\rho_1>\cdots>\rho_d>0$. Thus the coordinate pairs $(X_i,Y_i)$ are
independent. Gaussian marginals and specified correlations alone would not
suffice for the Hermite argument below. Consider arbitrary square-integrable
nonlinear encoders $F=(f_1,\ldots,f_m)$ satisfying

$$
\mathbb E F(X)=0,\qquad \mathbb E[F(X)F(X)^\top]=I_m.
$$

The objective is total squared Euclidean disagreement, summed over the $m$
representation coordinates and averaged over paired objects:

$$
L_{\rm sum}(F)=\mathbb E\|F(X)-F(Y)\|^2
     =2m-2\sum_{j=1}^m\langle f_j,Tf_j\rangle,
\qquad (Tf)(x)=\mathbb E[f(Y)\mid X=x].
$$

The per-coordinate view-agreement MSE is $L_{\rm sum}/m$. The repository's
alignment contribution is one quarter of that MSE, namely
$L_{\rm sum}/(4m)$. These positive rescalings have the same constrained
minimizers.

**Lemma: Hermite spectrum.** For normalized probabilists' Hermite polynomials
$h_n$ and multi-indices $\alpha\in\mathbb N^d$, define
$H_\alpha(x)=\prod_i h_{\alpha_i}(x_i)$. These form an orthonormal Gaussian
basis, and

$$
T H_\alpha=\lambda_\alpha H_\alpha,\qquad
\lambda_\alpha=\prod_i\rho_i^{\alpha_i}.
$$

The constant mode $\alpha=0$ is excluded by centering.

**Proof.** In one coordinate, condition on $X=x$ in the generating identity
$\exp(tY-t^2/2)=\sum_n h_n(Y)t^n/\sqrt{n!}$. The conditional Gaussian law gives
$\mathbb E[\exp(tY-t^2/2)\mid X=x]=\exp(\rho tx-(\rho t)^2/2)$.
Comparing coefficients yields the one-dimensional identity. Independent
coordinate pairs give the product identity.

**Lemma: agreement selects the largest Hermite eigenvalues.** The minimum
agreement loss is $2m-2\sum_{j=1}^m\lambda_{(j)}$, where the nonconstant
eigenvalues are sorted in decreasing order. Every minimizing coordinate span
is a top-$m$ eigenspace, allowing rotations inside ties.

**Proof.** Expand $f_j=\sum_\alpha c_{j\alpha}H_\alpha$. Orthonormality gives
$p_\alpha=\sum_j c_{j\alpha}^2\in[0,1]$ and $\sum_\alpha p_\alpha=m$.
The agreement score is $\sum_\alpha\lambda_\alpha p_\alpha$, which is maximized
by filling the largest eigenvalues first. Equality gives the asserted
eigenspaces. Since every $\rho_i<1$, only finitely many eigenvalues exceed any
positive threshold; the top modes exist.

**Theorem: sharp full-dimension threshold.** Set $m=d$.

- If $\rho_d>\rho_1^2$, every optimum is $F(X)=OX$ for an orthogonal matrix
  $O$, so it preserves the entire input.
- If $\rho_d<\rho_1^2$, every optimum is independent of $X_d$ and completely
  omits that factor, despite having covariance $I_d$.
- At equality, retaining and omitting optima both exist.

**Proof.** Every mode of total degree at least two has eigenvalue at most
$\rho_1^2$. In the first case, the $d$ linear coordinate modes therefore
strictly outrank every nonlinear mode. In the second case, the $d-1$ other
linear modes and $h_2(X_1)$ all have eigenvalues strictly larger than $\rho_d$.
Every mode involving $X_d$ has eigenvalue at most $\rho_d$, so none can occur
in an optimal top-$d$ span. At equality, choose either $X_d$ or $h_2(X_1)$ at
the tied cutoff.

For example, with two factors and $(\rho_1,\rho_2)=(0.6,0.2)$, every optimum
is a rotation of

$$
F(X)=\left(X_1,\frac{X_1^2-1}{\sqrt 2}\right).
$$

The output covariance is exactly $I_2$ and its participation ratio is exactly
2. Yet both coordinates describe only $X_1$. Its total squared Euclidean
disagreement is $4-2(0.6+0.36)=2.08$, better than the information-preserving
identity encoder's $4-2(0.6+0.2)=2.4$. Dividing by two coordinates gives
view-agreement MSE 1.04 versus 1.20. The repository's alignment contribution
is therefore 0.26 versus 0.30.

If $X_i=\sqrt{\rho_i}S_i+\sqrt{1-\rho_i}\epsilon_i$ with independent standard
Gaussian variables, the omitted shared factor $S_d$ has Bayes MSE 1 from the
representation, compared with $1-\rho_d$ from the original input. This is
actual information omission, not a difficult linear probe or small scale.

**Scope:** this theorem defeats covariance normalization and covariance-only
repairs. It is **not** by itself a counterexample to exact joint Gaussian
matching: the Hermite representation above is not jointly Gaussian. VISReg
explicitly includes distributional shape control, so calling this a VISReg
failure would be incorrect. Nor is this a global-optimum theorem for the
finite-weight SIGReg objective.

## 2. A conditional-innovation remedy with exact recovery

The intuition is to forbid a new coordinate from spending its capacity on a
predictable function of the coordinates already learned. Ordinary
decorrelation forbids only linear prediction.

Choose $f_j$ sequentially, freezing the earlier functions. At step $j$, solve
the population problem

$$
\max_f \mathbb E[f(X)f(Y)]
\quad\text{subject to}\quad
\mathbb E f=0,\quad \mathbb E f^2=1,\quad
\mathbb E[f(X)\mid F_{j-1}(X)]=0.
$$

For $j=1$, the last constraint is vacuous.

**Theorem: exact factor recovery.** Under the Gaussian assumptions above,
every sequential optimizer is $f_j(X)=\pm X_j$. Consequently, $d$ steps retain
all $d$ factors, with no lower bound on $\rho_d$ beyond positivity.

**Proof.** The largest nonconstant eigenvalue is $\rho_1$, uniquely achieved by
$X_1$. Suppose the previous coordinates are signed copies of $X_1,\ldots,X_{j-1}$.
Conditional centering removes precisely the Hermite modes that depend only
on these coordinates. Every remaining mode contains at least one coordinate
with index at least $j$, and its eigenvalue is at most $\rho_j$. Equality
requires exactly the linear mode $X_j$: adding any other Hermite degree
multiplies the eigenvalue by a number strictly below one, and using another
remaining coordinate gives a strictly smaller correlation. This proves the
induction.

This is a population optimization theorem, not a guarantee that an
adversarial neural predictor estimates conditional expectations correctly.
The method uses view pairs but does not require the factor labels or the
values of the correlations. Unknown invertible changes of input coordinates
do not change the functional optimization problem when the encoder class is
unrestricted: the functions recovered are the corresponding latent coordinate
functions of the observed input.

### A per-step approximation bound

Assume the previous coordinates have been recovered **exactly**. For $j\ge2$
let

$$
\lambda_*=\max\{\rho_{j+1},\rho_1\rho_j\},\qquad
\gamma_j=\rho_j-\lambda_*>0,
$$

where $\rho_{d+1}=0$. This is the largest eigenvalue in the admissible space
after excluding $X_j$. At $j=1$, use
$\lambda_*=\max\{\rho_2,\rho_1^2\}$.

Suppose a centered, unit-variance candidate has conditional leakage
$\delta=\|\mathbb E[f\mid X_1,\ldots,X_{j-1}]\|_2^2\le\varepsilon$
and agreement score at least $\rho_j-\eta$. Write $a=\langle f,X_j\rangle$.
For $j\ge2$,

$$
1-a^2\le
\frac{\eta+(\rho_1-\lambda_*)\varepsilon}{\gamma_j}.
$$

At $j=1$ there is no leakage term.

**Proof.** The components along $X_j$, along the previously recovered
sigma-algebra, and along all other modes have squared norms $a^2,\delta$,
and $1-a^2-\delta$. Their scores are bounded by $\rho_j$, $\rho_1$, and
$\lambda_*$ respectively. Thus

$$
\rho_j-\eta
\le \rho_j a^2+\rho_1\delta+\lambda_*(1-a^2-\delta),
$$

which rearranges to the claim. A unit-variance linear probe of $f$ for $S_j$
then has MSE $1-\rho_j a^2$, at most the input Bayes MSE plus
$\rho_j[\eta+(\rho_1-\lambda_*)\varepsilon]/\gamma_j$.

**Important limitation:** this does not justify recursively substituting
approximately recovered previous coordinates. Small $L^2$ feature error
need not control the generated sigma-algebra. An end-to-end approximate
theorem needs additional regularity, restricted predictor classes, or a
separate argument.

## 3. Fixed-witness certificates and a constructive improvement rule

This alternative avoids demanding a special Gaussian model. Let $(X,Y)$
have any fixed joint distribution on standard Borel spaces. It asks whether
the representation retains the input's ability to predict a specified,
frozen family of square-integrable cross-view targets. The encoder is a
deterministic measurable function of $X$. All population statements below
condition on any randomness used to train or choose the fixed functions.

Let $\Psi(Y)=(\psi_1(Y),\ldots,\psi_m(Y))$ be centered and orthonormal in
$L^2(P_Y)$ under the **population** distribution. These targets must be fixed on the input side; the encoder must
not be allowed to make them trivial. Define the Bayes teacher
$G(X)=\mathbb E[\Psi(Y)\mid X]$ and $Z=f(X)$.

For any unit vector $c$, the increase in the optimal squared prediction
error of $c^\top\Psi(Y)$ caused by using $Z$ instead of $X$ is

$$
\Delta_c(Z)
=\mathbb E\left[c^\top\{G(X)-\mathbb E[G(X)\mid Z]\}\right]^2
=c^\top B_Zc,
$$

where

$$
B_Z=\mathbb E[(G-\mathbb E[G\mid Z])(G-\mathbb E[G\mid Z])^\top].
$$

This follows by orthogonal decomposition of conditional expectations.
Consequently the worst error increase over the entire witness span is
$\lambda_{\max}(B_Z)$. No decoder architecture restriction is imposed in this
population certificate.

### Constructive worst-witness augmentation

Let $c$ be a unit leading eigenvector of $B_Z$. Append the scalar
$q(X)=c^\top G(X)$ to the representation: $Z'=(Z,q(X))$.

**Theorem: monotone repair.**

$$
0\preceq B_{Z'}\preceq B_Z,\qquad B_{Z'}c=0,\qquad
\mathrm{tr}(B_{Z'})\le\mathrm{tr}(B_Z)-\lambda_{\max}(B_Z).
$$

Every nonzero step decreases the rank by at least one. At most $m$ such
additions preserve the Bayes risk of every target in the witness span.

**Proof.** The conditional-variance decomposition gives

$$
B_Z-B_{Z'}=\mathbb E[(\mathbb E[G\mid Z']-\mathbb E[G\mid Z])
(\mathbb E[G\mid Z']-\mathbb E[G\mid Z])^\top]\succeq0.
$$

The appended coordinate makes $c^\top G$ measurable, so
$c^\top B_{Z'}c=0$, and positive semidefiniteness implies $B_{Z'}c=0$.
The trace decrease is at least its quadratic form along $c$. Existing null
directions remain null, while $c$ is a new one whenever its eigenvalue was
positive.

**Approximate step.** If the chosen witness satisfies
$c^\top B_Zc\ge\lambda_{\max}(B_Z)-\nu$ and the appended coordinate obeys
$\mathbb E(\widehat q-c^\top G)^2\le\epsilon^2$, then

$$
\mathrm{tr}(B_{Z'})
\le \mathrm{tr}(B_Z)-\lambda_{\max}(B_Z)+\nu+\epsilon^2.
$$

Indeed, the conditional variance of $c^\top G$ after appending $\widehat q$
is at most the risk of using $\widehat q$ as its predictor, namely
$\epsilon^2$. The same positive-semidefinite trace argument applies.

This is a constructive training target with an explicit progress bound.
It requires growing representation capacity, access to accurate teachers,
and approximate optimization. It does not prove that a fixed-width encoder
can satisfy every task, or that raw-input information is always desirable.
For linear Gaussian witnesses it reduces to familiar spectral residual
selection; that special case is not an algorithmic novelty claim.

### A finite-sample certificate with honest teacher error

Suppose an approximate fixed teacher $\widehat G(X)$ has a justified
population error bound $\alpha$ satisfying

$$
\sup_{\|c\|=1}\mathbb E[c^\top(\widehat G-G)]^2\le\alpha^2.
$$

For any square-integrable student $h(Z)$, let
$C=\mathbb E[(\widehat G-h(Z))(\widehat G-h(Z))^\top]$. Then

$$
\lambda_{\max}(B_Z)\le
\left(\alpha+\sqrt{\lambda_{\max}(C)}\right)^2.
$$

**Proof.** For every $c$, conditional projection minimizes error among all
functions of $Z$. Its distance from $c^\top G$ is therefore no larger than
the distance to $c^\top h(Z)$. Apply the triangle inequality in $L^2$ and
then take the supremum over $c$.

For a simple explicit validation bound, freeze the witness family, encoder,
teacher, and student before drawing $n$ independent validation inputs from
the population marginal $P_X$. Assume the residual
vector $r=\widehat G-h(Z)$ satisfies $\|r\|_2\le R$ almost surely. Set
$\widehat C=n^{-1}\sum_{\ell=1}^n r_\ell r_\ell^\top$. With probability
at least $1-\delta$,

$$
\lambda_{\max}(B_Z)\le
\left[
\alpha+\sqrt{\lambda_{\max}(\widehat C)
+R^2\sqrt{\frac{2(m\log 9+\log(2/\delta))}{n}}}
\right]^2.
$$

**Proof of the sampling term.** A $1/4$-net of the unit sphere has at most
$9^m$ points. For a fixed net point, $(c^\top r)^2\in[0,R^2]$, so Hoeffding's
inequality applies. Union-bound over the net and use
$\|A\|_{\rm op}\le2\max_{\rm net}|c^\top Ac|$ for a symmetric matrix.
This intentionally simple bound is conservative. Gaussian residuals require
a different tail assumption or a separately bounded truncation bias.

A finite collection of $K$ candidates, all constructed without this validation
set, can be covered by replacing $\delta$ with $\delta/K$. Adaptive use of
the validation set requires fresh data or a suitable uniform generalization
bound. A low loss against an underfit teacher is not a certificate:
$\widehat G=h=0$ gives zero observed residual regardless of what the true
$G$ contains. The error term $\alpha$ cannot simply be omitted. A population
teacher guarantee needs a structural argument, a proved approximation and
estimation bound, or an independent valid certificate. If that guarantee
holds only with probability $1-\delta_T$, the combined certificate has
confidence at least $1-\delta-\delta_T$.

Population witness normalization is also an assumption, not a consequence
of whitening an observed batch. For a centered witness vector with population
Gram matrix $M$ satisfying $\|M-I\|_{\rm op}\le\zeta<1$, the displayed bound,
divided by $1-\zeta$, bounds the worst gap over targets of population variance
one in its span. This follows from
$c^\top Mc=1\Rightarrow\|c\|^2\le1/(1-\zeta)$. Establishing the Gram bound
requires its own assumption or validation confidence allowance.

### What a finite witness family misses

Work throughout on the centered spaces
$T:L^2_0(P_Y)\to L^2_0(P_X)$, where
$T\psi=\mathbb E[\psi(Y)\mid X]$, and let $\Pi_m$ project onto the frozen
witness span. If $\|T(I-\Pi_m)\|_{\rm op}\le\tau$, then the unrestricted
absolute Bayes-risk gap satisfies

$$
\|(I-P_Z)T\|_{\rm op}^2
\le \lambda_{\max}(B_Z)+\tau^2.
$$

Here $P_Z$ is conditional projection onto centered functions of $Z$.
For a unit target split into witness and orthogonal parts, bound the two
residuals by $\sqrt{\lambda_{\max}(B_Z)}\|\Pi_m\psi\|$ and
$\tau\|(I-\Pi_m)\psi\|$, then apply Cauchy--Schwarz.
For the jointly Gaussian pairs of Section 1, choosing all **nonconstant**
Hermite modes with eigenvalue above $\tau>0$ gives a finite witness family
and a known spectral-tail bound. Excluding constants from the operator
domain is necessary: otherwise the omitted constant mode has eigenvalue 1.

Absolute error tolerances can hide weak but predictable factors. Relative
preservation can correct that, but it needs a predictability floor. For
example, over a spectral subspace on which
$\|T\psi\|_2\ge\tau\|\psi\|_2$, an absolute error increase of $\epsilon$
implies a relative error increase at most $\epsilon/\tau^2$.

Without a floor, the relative criterion is too demanding. In the Gaussian
model every nonconstant Hermite eigenvalue is positive, so the range of $T$
is dense in centered $L^2(P_X)$. For any representation whose measurable
function space is a proper subspace of that space,

$$
\sup_{\psi:T\psi\ne0}
\frac{\|(I-P_Z)T\psi\|_2^2}{\|T\psi\|_2^2}=1.
$$

To prove it, approximate a unit function orthogonal to the representation
space by elements of the dense range. Thus unrestricted relative protection
demands full input sufficiency, including arbitrarily weakly predictable,
high-order targets. The witness family and predictability threshold are
substantive modeling choices.

## 4. Prior art and the defensible contribution boundary

- The conditional-expectation spectrum and maximal-correlation machinery are
  classical. The Hermite calculation above is a self-contained derivation,
  not a claim to a new spectral identity. See the
  [maximal-correlation exposition](https://web.mit.edu/18.338/www/2016s/projects/makur_report.pdf).
- Spectral interpretations of SSL are established in
  [HaoChen et al. (NeurIPS 2021)](https://papers.nips.cc/paper/2021/hash/27debb435021eb68b3965290b5e24c49-Abstract.html)
  and [Balestriero and LeCun (2022)](https://arxiv.org/abs/2205.11508).
  Merely saying that SSL selects dominant eigenfunctions is not new.
- [Dsilva et al.](https://arxiv.org/abs/1505.06118) already identify repeated
  eigendirections in diffusion maps and use regression to remove them.
  The idea of rejecting nonlinear harmonics of earlier features is therefore
  a serious prior-art overlap, not a new general principle.
- [SSLPM](https://arxiv.org/abs/2412.01926) already combines invariance with
  nonlinear predictability minimization, building on older predictability
  minimization. A new predictor-based redundancy penalty alone is insufficient
  for novelty.
- The local [VISReg paper](../../papers/VISReg.pdf), Section 3.1, explicitly
  distinguishes covariance from full distributional shape. The Hermite
  counterexample must not be presented as a refutation of that distinction.
  [LeJEPA](../../papers/LeJEPA.pdf), [KerJEPA](../../papers/KerJEPA.pdf), and
  [Shared Gaussianization](../../papers/SharedGaussianization.pdf) likewise
  require comparison with their actual distributional objectives.

A potentially useful theory contribution is the combination of a sharp
factor-omission threshold, a precise sequential recovery theorem, and a
fixed-witness repair/certification result that exposes capacity, teacher error,
spectral tails, and predictability thresholds. Whether that combination is
novel or sufficient for a workshop paper still requires a broader literature
check. None of these derivations proves practical finite-sample optimization
of a neural implementation.
