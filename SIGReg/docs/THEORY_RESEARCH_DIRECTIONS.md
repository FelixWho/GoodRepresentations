# What should a representation preserve?

**Theory review and research proposal — 2 November 2026.**

**Status:** this is the earlier exploratory review. The chosen contribution is
now [the precision-sampling proposal](PRECISION_SAMPLING.md), which develops one
specific failure, algorithm, and set of guarantees. The alternatives below are
retained as mathematical background, not as competing recommendations.

The [direct nonlinear SIGReg extension](../theory/NONLINEAR_SIGREG_COLLAPSE.md)
subsequently establishes a separate selective-removal theorem for the actual
finite-batch loss. It does not rely on the covariance-only or arrow-folding
counterexamples discussed below.

This review distinguishes **a well-shaped representation** from **one that
preserves what the input can predict**. These are different properties, but
preserving every predictable feature is not automatically desirable: an
augmentation can intentionally remove a predictable nuisance.

This document separates proved statements, established prior art, and proposed
training algorithms. “Derived here” means derived for this project, **not**
verified as a new result in the literature. No new training experiments were
run for this theoretical investigation. The earlier CNN experiments motivate
the question but do not establish any theorem below.

Read the explanations here first. Complete derivations are in
[Gaussian folding](../theory/GAUSSIAN_FOLDING_DRAFT.md) and
[nonlinear innovation](../theory/NONLINEAR_INNOVATION_DRAFT.md).
The [smooth-view extension](../theory/SMOOTH_FOLDING_EXTENSION.md) removes the
exactly shared continuous component for the comparative and robust-risk results.
The original linear proof remains in [failure modes](FAILURE_MODES.md) and
[the formal note](../theory/main.tex).

## 1. Three failures with different mathematical scope

| Failure | Encoder class and assumptions | What is proved |
|---|---|---|
| Random slices underprice a missing direction | Unrestricted linear encoders; the repository's jointly Gaussian two-view model | Under the stated sufficient condition, every global optimum of the expected finite-batch alignment–SIGReg loss discards the weaker factor group. |
| Different coordinates repeat the same underlying clue | Arbitrary square-integrable nonlinear encoders; jointly Gaussian views; exact output covariance identity | When the weakest correlation is below the square of the strongest, every covariance-normalized agreement optimum omits the weakest factor. |
| A nonlinear fold erases a clue without changing the cloud | A constructed two-dimensional positive-pair law with Gaussian marginals; continuous encoders are sufficient | Every ideal population optimum loses a noisy shared bit, despite a feasible, perfectly Gaussian output with full covariance rank and locally nonsingular Jacobian. |

The last two results do **not** follow merely because neural networks contain
linear maps. A minimizer over a smaller class need not minimize over a larger
class. They have separate proofs.

### Linear suppression: geometry is priced too cheaply

The existing theorem already averages over all projection directions. It is
therefore not explained by unlucky random samples. In a certified setting,
4,096 input factors have correlations 0.6 and 0.2, and every optimum discards
the weaker half. A discarded unit-variance shared factor has optimal
prediction MSE 1, whereas its original noisy coordinate permits MSE 0.8.

Changing an unbiased sampling scheme cannot remove a bad population optimum.
Changing the population penalty can address this particular linear failure;
our matched spectral control gives such a theorem in an overlapping regime.
That is not a nonlinear content-retention guarantee.

### Nonlinear redundancy: two numbers can describe one clue twice

Suppose two independent Gaussian coordinates have cross-view correlations
0.6 and 0.2. The encoder

$$
F(X)=\left(X_1,\frac{X_1^2-1}{\sqrt 2}\right)
$$

has zero mean and covariance $I_2$. Both coordinates describe only the first
factor. The second coordinate agrees across views with correlation
$0.6^2=0.36$, which is greater than the weak factor's correlation 0.2.
Consequently, covariance-normalized agreement prefers the repeated clue.

The general threshold is sharp: for distinct correlations
$1>\rho_1>\cdots>\rho_d>0$ and $d$ output coordinates,

$$
\rho_d>\rho_1^2
\quad\Longrightarrow\quad
\text{every optimum preserves all coordinates},
$$

whereas

$$
\rho_d<\rho_1^2
\quad\Longrightarrow\quad
\text{every optimum ignores the weakest coordinate}.
$$

The proof uses Hermite polynomials: nonlinear features of a strong factor
can have larger cross-view correlations than linear features of a weak one.
This is a specialization of established spectral and maximal-correlation
theory. It defeats covariance-only repairs. **It does not defeat exact
Gaussian shape matching:** the displayed output is not jointly Gaussian.

### Nonlinear folding: even perfect Gaussian shape is insufficient

**Interpretation:** the example below is a counterexample to preservation of
all statistically predictable content. It is not a task failure if arrow
direction is deliberately declared irrelevant by the flipping augmentation.
A downstream task requiring that direction conflicts with that invariance.
The current proposal therefore does not use this example as its central failure.

Imagine a randomly oriented arrow. The two views agree on its length and
undirected orientation, but each can flip its direction with probability
$q$, where $0<q<1/2$.

Choose the arrow distribution so each view is exactly a two-dimensional
standard Gaussian. Now double its angle while keeping its length:

$$
F(r\cos\theta,r\sin\theta)
=r(\cos 2\theta,\sin 2\theta).
$$

Opposite arrows become the same arrow. Yet the output is still exactly
standard Gaussian. The two outputs agree perfectly. The original direction
bit disappears.

This map is continuous and globally 2-Lipschitz. Away from the origin, its
Jacobian singular values are 1 and 2. Thus covariance rank, exact Gaussian
shape, and a local minimum-Jacobian-singular-value check all miss the loss.
The problem is a global many-to-one map.

For a nonnegative Gaussian discrepancy $D$, consider the repository's
two-dimensional alignment normalization:

$$
J(f)=\frac18\mathbb E\|f(X^{(1)})-f(X^{(2)})\|^2
      +\beta D(P_{f(X)},\mathcal N(0,I_2)).
$$

The fold achieves zero. Every global minimizer must therefore agree exactly
across views. Because opposite signs occur with positive probability for
every underlying arrow, that forces every minimizer to identify the two
signs. **Every optimum loses the bit**, not just one specially chosen solution.

For the latent bit encoded as $-1$ or $+1$, optimal prediction MSE rises from
$4q(1-q)$ using the input to 1 using the optimal representation. Optimal
classification error rises from $q$ to $1/2$. These are different metrics.
For example, $q=0.1$ gives bit MSE 0.36 versus 1 and classification error
10% versus 50%.

There is also a finite-batch extension. The fold preserves the entire input
marginal. For any encoder $f$, composing it with the fold preserves its output
marginal while eliminating disagreement. Hence the expected implemented
per-view SIGReg objective strictly improves whenever $f$ has nonzero
alignment. In a class closed under this composition, **any attained global
minimum also loses the bit**, even with the finite-batch bias and finite
frequency grid. A fixed finite CNN class need not have that closure.

The construction has Gaussian marginal views, **not a jointly Gaussian pair**.
It has an exactly shared continuous component and a noisier shared bit.
This is a controlled counterexample, not a model of every image dataset.
Smooth even maps can approximate the fold arbitrarily well while preserving
its exact bit loss.

The exact shared continuous component makes the original pair's mutual
information infinite. The proofs use finite squared prediction errors and
do not subtract infinite mutual informations. Adding independent Gaussian
noise to the views gives a smooth, positive joint density and finite mutual
information. Both the input and folded-output marginals remain exactly
Gaussian. For sufficiently small view noise, the fold still strictly improves
the objective over the identity while losing the bit. This extension proves
a strict preference comparison, not the same zero-loss all-minimizer theorem.

### Near-optimality becomes a downstream failure under noise

The exact theorem is not the only result. Add independent Gaussian
representation noise with fixed standard deviation $\sigma>0$ to an arbitrary
encoder's output. Let $A(f)$ denote the alignment term above. Then

$$
\mathrm{MMSE}(B\mid f(X^{(1)})+\sigma\xi)
\ge
\max\left\{
4q(1-q),\
1-\frac{(1-2q)^2 A(f)}{q(1-q)\sigma^2}
\right\}.
$$

Thus driving alignment toward zero forces robust bit prediction toward its
no-information MSE of 1. For the nonnegative population objective,
$A(f)\le J(f)$, so the same conclusion follows from approaching its optimum.
The statement holds for arbitrary nonlinear encoders, not only the exact
fold. The proof uses a binary Gaussian-channel information bound.

The noise is a specified evaluation channel; it is not noise we measured
during training. The result does not imply noiseless information erasure for
every nearly optimal encoder. A vanishingly small signal can still be decoded
in exact arithmetic.

The [smooth-view extension](../theory/SMOOTH_FOLDING_EXTENSION.md) proves a
corresponding bound for **every near-minimizer** when the view pair has a smooth
positive density. For a concrete analytic example, take flip probability
0.1, view-noise standard deviation 0.001, and representation-noise standard
deviation 0.03 in fixed coordinate units. The input's optimal bit MSE is
approximately 0.3606; every attained population global minimizer has noisy-code
bit MSE at least 0.9842. These are consequences of formulas, not experiment
results. The encoder class must contain the fold, and the regularizer must be
a nonnegative population discrepancy vanishing at the Gaussian target.

## 2. What the four local papers establish—and what remains

| Paper | The useful contribution | The remaining issue for this project |
|---|---|---|
| [LeJEPA](../../papers/LeJEPA.pdf), §3 and §4 | Geometry matters for downstream estimators; a scalable Gaussianity statistic can shape representations. The linear-probe comparison explicitly keeps the feature span fixed. | Training can change which features survive. Geometry conditional on retained content does not prove content preservation. |
| [KerJEPA](../../papers/KerJEPA.pdf), §3.4 and Theorems 1–2 | Identifies the induced kernel, distinguishes the discrepancy from its estimator, and supplies alternative kernels and estimators. | A stronger or more accurately estimated marginal test cannot distinguish the identity and fold by their marginal laws. |
| [VISReg](../../papers/VISReg.pdf), §3.1, Figure 2 | Separates scale and shape and studies the corrective signal near collapse. | The fold has correct scale and shape already. A stronger anti-shrinkage gradient cannot certify preservation of the missing bit. |
| [Shared Gaussianization](../../papers/SharedGaussianization.pdf), Propositions 1–2, Theorems 1–3, §5–6 | Connects a paired Gaussianity test to ideal population InfoNCE and analyzes nuisance incentives and finite-batch bias. | Agreement and uniformity of normalized directions can hold after losing a noisy shared factor. Its contrastive certificate is not an all-factor retention theorem. |

These are limitations of what the guarantees establish, not claims that the
papers are mathematically refuted. In particular, SG acts on normalized
directions: its zero-set statement alone does not constrain information
stored separately in an unnormalized encoder's radius.

The central distinction is **statistical predictability versus exact
invariance**. A noisy clue can be informative across views without taking the
same value in both. Enforcing exact agreement can remove it. Whether it is
semantically useful requires a task assumption; unlabeled pairs alone cannot
decide that all shared variation is desirable.

## 3. Preferred proposal: protect predictable signals with a budget

The training question should include:

> Can the original input still predict something in the other view that the
> representation has stopped making available?

The target must be measured in the original view or an independently protected
reference. A critic that sees only the current codes cannot discover a factor
both codes have already erased.

### A precise objective

Write the two views as $X,Y$ and the representation as $Z=f(X)$. Choose a fixed
finite family of centered, orthonormal target functions
$\Psi(Y)=(\psi_1(Y),\ldots,\psi_m(Y))$. These can include nonlinear functions;
their labels are computed from the other view, not supplied semantic labels.
Theoretical coverage depends on the chosen family.

Define the full-input conditional predictor and its covariance:

$$
G(X)=\mathbb E[\Psi(Y)\mid X],
\qquad V=\mathbb E[G(X)G(X)^\top].
$$

The information about these predictions that the representation omits is

$$
B_Z=\mathbb E[(G-\mathbb E[G\mid Z])
              (G-\mathbb E[G\mid Z])^\top].
$$

For any coefficients $a$, the exact increase in optimal prediction MSE for
$a^\top\Psi(Y)$ is $a^\top B_Za$. This follows from the orthogonality of
conditional expectations and is an established sufficiency principle.

Use a positive predictability floor $\tau$ and define

$$
\mathcal C_\tau(f)
=\sup_{a\ne0}\frac{a^\top B_Za}{a^\top(V+\tau I)a}
=\lambda_{\max}\left((V+\tau I)^{-1/2}B_Z(V+\tau I)^{-1/2}\right).
$$

Intuition: penalize the **worst fraction of a predictable signal that is lost**,
with a floor that prevents almost unpredictable targets from dominating.
An average loss can sacrifice one weak signal to improve many strong ones;
this worst-direction budget explicitly limits that trade.

The proposed constrained training problem is

$$
\min_f J_{\rm base}(f)
\quad\text{subject to}\quad \mathcal C_\tau(f)\le\varepsilon.
$$

The base objective can keep useful SIGReg or VISReg geometry. The extra
constraint asks a different question from Gaussianity.
A finite soft penalty is not an unconditional certificate: one must verify
the achieved budget or prove an appropriate penalty-weight bound.

### The guarantee is valid for nonlinear encoders

If the budget holds, every unit-coefficient target in the witness span has
excess Bayes MSE at most

$$
\Delta_a\le\varepsilon(v_a+\tau),
\qquad v_a=a^\top Va.
$$

If $v_a\ge\tau$, at most $2\varepsilon$ of that target's full-input predictable
variance is lost. This is a population property of the achieved representation;
it does not require the encoder to be linear or a global optimizer.

For the repository's Gaussian latent model, choose the coordinate targets
$\psi_i(Y)=Y_i$. For **any nonlinear encoder**, the identity

$$
\mathrm{MMSE}(S_i\mid Z)
=1-\rho_i+\rho_i\,\mathbb E[\mathrm{Var}(X_i\mid Z)]
$$

gives

$$
\mathrm{MMSE}(S_i\mid Z)
\le 1-\rho_i+\varepsilon\left(\rho_i+\frac{\tau}{\rho_i}\right).
$$

If $\tau\le\rho_i^2$, the excess is at most $2\varepsilon\rho_i$:
the guarantee scales with how much signal the original view contained.
This is a direct downstream guarantee, not a statement about covariance rank.

The construction also catches the nonlinear fold. Include the opposite-view
sign bit as a target function. Put $c=1-2q$ and $r=c^2$. Its conditional
predictor is $rB_1$, and the folded representation loses all its variance.
Its normalized omitted-predictability score is

$$
\frac{r^2}{r^2+\tau}.
$$

For $\tau\le r^2$, this is at least $1/2$, while the identity's score is zero.
More generally, satisfying the budget for this witness guarantees

$$
\mathrm{MMSE}(B\mid Z)
\le 4q(1-q)+c^2\varepsilon\left(1+\frac{\tau}{r^2}\right).
$$

The guarantee therefore rules out the precise content loss that Gaussianity
cannot detect—provided this witness is included or discovered.

### What a practical algorithm would do

1. Learn predictors of a diverse set of opposite-view target functions from
   the original input. Freeze those predictors and targets during an encoder
   update stage; use independent data to assess predictability.
2. Train small heads to recover those predictable components from the current
   representation. Form the normalized second-moment matrix of their prediction
   residuals.
3. Find its leading eigenvector. This gives the combination of predictable
   targets currently being lost most severely.
4. Give that witness more training weight, or enforce its budget with a dual
   multiplier. Recompute after the encoder improves.
5. Audit previously protected witnesses as well as new ones. Newly mined
   witnesses require fresh audit data or a valid uniform statistical bound.

This adapts **which missing predictable content receives attention**, rather
than only choosing directions in the output cloud. With exact conditional
teachers, any achieved small prediction-head residual upper-bounds the true
omission. A weak head makes the test conservative; a weak full-input teacher
can make it falsely reassuring.

For a differentiable prediction-head residual loss with a frozen teacher
and normalizer, the maximum-eigenvalue criterion is a defined scalar objective.
The unit-sphere maximum is attained; under the usual envelope regularity
conditions, holding an exact maximizing witness fixed gives a valid
directional gradient or generalized subgradient. The ideal Bayes residual
$B_Z$ need not itself vary smoothly with encoder parameters.

For robustness to small numerical signals, place a specified noise channel
before the prediction heads and constrain representation energy. The same
conditional-prediction identity then measures preservation through that
channel. Without energy control, rescaling the code could trivially overwhelm
fixed noise. No claim is made that this extra training cost is yet worthwhile.

### A constructive progress theorem, with an explicit capacity cost

There is a simple version that has a monotone repair guarantee. With exact
teachers, select a unit leading eigenvector of the raw residual matrix $B_Z$
and append the corresponding scalar $a^\top G(X)$ to the representation,
keeping existing coordinates.

The residual covariance decreases in the positive-semidefinite order, its
trace decreases by at least its largest eigenvalue, and a nonzero step removes
at least one residual direction. After at most $m$ exact additions, every
target in the fixed witness span has its original Bayes prediction risk.
Apply this statement to the normalized teacher
$(V+\tau I)^{-1/2}G$ for the relative version; its progress guarantee concerns
the normalized residual trace.

An approximate selected direction with score error $\nu$ and an appended
prediction with squared error at most $\eta^2$ guarantees trace improvement
of at least the previous largest eigenvalue minus $\nu+\eta^2$.
The [proof](../theory/NONLINEAR_INNOVATION_DRAFT.md#constructive-worst-witness-augmentation)
states the assumptions.

This proves a repair mechanism when capacity can grow. Distilling these
features back into a fixed-width CNN without losing the guarantee is an
open algorithmic problem; it is not solved by the theorem.

### Statistical and novelty limits

The full-input conditional predictors are unknown. A finite-sample certificate
needs their approximation error, independent auditing, and bounds on unseen
witnesses. The [proof note](../theory/NONLINEAR_INNOVATION_DRAFT.md#a-finite-sample-certificate-with-honest-teacher-error)
includes an explicit teacher-error term and a conservative concentration bound.
Removing that term is invalid.

Some restriction on the audited targets or their predictability is essential.
An unrestricted relative supremum can equal
1 for every insufficient Gaussian representation, including ones missing only
arbitrarily weak high-order signals. A finite witness family or a minimum
predictability scale is a substantive modeling choice, not an implementation
detail. Positive $\tau$ stabilizes this proposal; a fixed finite family with
well-conditioned $V$ could instead use $\tau=0$.

There is a useful explicit error budget. Suppose the full-input teacher has
worst-direction root-mean-square error at most $\alpha$, its estimated
predictability matrix differs from $V$ in operator norm by at most $\nu$,
and a valid independent audit bounds the residual covariance error by
$\kappa I$. If the measured student residual matrix is at most
$\varepsilon(\widehat V+\tau I)$, then

$$
\mathcal C_\tau(f)
\le
\left[
\frac{\alpha}{\sqrt{\tau}}
+\sqrt{\varepsilon(1+\nu/\tau)+\kappa/\tau}
\right]^2.
$$

To see this, apply the $L^2$ triangle inequality to the teacher error and
student residual in every direction, use
$\widehat V+\tau I\preceq V+(\tau+\nu)I$, and divide by the true predictable
energy plus its floor. This makes the trade-off explicit: protecting weaker
signals requires more accurate teachers and audits. The terms cannot be
set to zero merely because training loss is small.

Conditional sufficiency, residual dependence, and teacher–student prediction
are **not new principles**. The candidate contribution would have to be the
specific weak-signal guarantee, statistically justified dynamic witness
selection, and demonstrated training benefit at a measured cost.
We have not established that this proposed algorithm is novel or empirically
better.

## 4. Second proposal: learn a new clue, not another function of an old clue

For the jointly Gaussian model, a simpler sequential objective has an exact
recovery theorem. Freeze the previously learned coordinates $F_{j-1}$, then
choose a centered, unit-variance feature maximizing cross-view correlation
subject to

$$
\mathbb E[f_j(X)\mid F_{j-1}(X)]=0.
$$

Ordinary decorrelation only prevents a new feature from being a **linear**
combination of old ones. Conditional centering prevents any predictable
function of them. After learning $X_1$, it therefore excludes $X_1^2$.

Under the strict Gaussian-correlation assumptions, every exact sequential
optimizer recovers the next coordinate, up to sign. After $d$ steps, all
factors are recovered, however weak their positive correlations are. The
functional statement also holds after unknown invertible nonlinear rendering
of the inputs, provided the encoder class can represent the inverse
coordinate functions.

This is a real recovery guarantee but has significant limitations: exact
conditional projection, sequential optimization, and sufficient capacity.
The approximation bound currently assumes previously recovered coordinates
are exact. It is not an end-to-end guarantee for adversarial neural training.

This direction has especially close prior art: repeated eigendirection removal
in diffusion maps and SSL predictability minimization. Its plausible
contribution is a sharp omission/recovery analysis and a useful practical
variant, not inventing nonlinear redundancy reduction.

## 5. What dynamic direction sampling can and cannot establish

If adaptive slices are importance-corrected to estimate the original uniform
objective, the expected gradient is unchanged. They can improve variance or
optimization, but the bad global minima remain.

Unweighted adaptive sampling changes the effective criterion. If the sampler
depends on the encoder and its dependence is detached, the update need not
be the gradient of the sampler-averaged loss. Exact worst-direction selection
or a specified soft maximum can have a valid objective; their guarantees must
be proved for that new objective.

Every output-only Gaussianity test still accepts the folded Gaussian cloud.
Adaptive directions are therefore a possible remedy for the linear
underpricing problem, not a general remedy for nonlinear information loss.
Nonuniform slicing itself also has substantial existing literature.

## 6. A realistic workshop contribution

The most defensible paper question is:

> When does a perfect anti-collapse score still destroy predictable information,
> and what additional certificate can prevent that?

A focused submission could contain:

1. The existing unrestricted linear collapse theorem, clearly separated from
   the new nonlinear examples.
2. The two-dimensional Lipschitz Gaussian-folding construction, its
   all-minimizer result, its finite-batch composition extension, and the
   quantitative noisy-decoding bound.
3. A defined input-relative retention constraint, with a downstream-risk
   theorem and an honest finite-witness/teacher-error certificate.
4. A small implementation of dynamic witness protection, tested against
   SIGReg, VISReg, a KerJEPA discrepancy, SG with its alignment term, and
   relevant redundancy/sufficiency baselines.

The current linear and synthetic-CNN results already support the motivation.
They do not validate the proposed remedies. Useful further experiments would
test the folding example, nonlinear rendered versions of the Gaussian model,
weak-signal retention, private-noise rejection, computation, and sensitivity
to the predictability floor. For a theory-focused workshop, a broad
ImageNet-scale claim is unnecessary.

The decision criterion is concrete: the new method must preserve weak
predictable targets **without merely increasing representation energy,
copying all private noise, adding unreported teacher information, or using
much more computation without accounting for it**.

The most credible novelty claim would be the precise theorem-and-certificate
package. Publication suitability and novelty remain research judgments,
not established facts.

## 7. Prior art that materially constrains the claim

The four local papers were read at the relevant theorem/algorithm sections.
The following primary sources rule out several superficial novelty claims:

- [Robinson et al., NeurIPS 2021: Can contrastive learning avoid shortcut solutions?](https://proceedings.neurips.cc/paper/2021/hash/27934a1f19d678a1377c257b9a780e80-Abstract.html).
  Section 2.2 and the supplement already exhibit feature suppression at ideal
  alignment/uniformity solutions. Our fold must be presented as a more
  specific quantitative construction, not the first discovery of the issue.
- [Kleinman et al., NeurIPS 2023: Gács–Körner Common Information Variational Autoencoder](https://arxiv.org/abs/2205.12239).
  Exact common functions and broader statistical dependence are distinct
  notions of shared information. That distinction itself is established.
- [Fukumizu, Bach, and Jordan, Annals of Statistics 2009: Kernel dimension reduction in regression](https://arxiv.org/abs/0908.1854).
  Conditional covariance and optimal prediction residuals already
  characterize sufficient dimension reduction.
- [Zhang et al., UAI 2011: Kernel-based Conditional Independence Test](https://proceedings.mlr.press/r9/zhang11b.html).
  Residual-function characterizations of conditional independence predate
  any proposed residual critic here.
- [Federici et al., ICLR 2020: Learning Robust Representations via Multi-View Information Bottleneck](https://arxiv.org/abs/2002.07017).
  Cross-view sufficiency and its relation to downstream tasks are established.
- [Zheng, Lin, and Huang: Deep Sufficient Representation Learning via Mutual Information](https://arxiv.org/abs/2207.10772).
  Sufficiency combined with a prescribed representation distribution is
  already a research direction.
- [Xu and Zheng, JMLR 2024: Neural Feature Learning in Function Space](https://www.jmlr.org/papers/v25/23-1202.html).
  Dependence components, supplied features, and residual feature learning
  are closely related to the proposed witnesses.
- [Henzi, Liu, and Shen: Sufficiently Reduced Distributional Regression](https://arxiv.org/html/2609.29291).
  Theorem 1 characterizes sufficiency through proper-score excess and
  motivates neural sufficient representations. A zero-excess characterization
  is not a new contribution by itself.
- [Tang, Tan, and Han: Sharp Regret Bounds and a Task-Covariance Correction for Spectral Representation Learning](https://arxiv.org/abs/2609.15825).
  An explicit task-covariance correction and a labeled task-bank diagnostic
  already address mismatches between spectral features and task preferences.
  Merely proposing task reweighting is not enough; input-derived witnesses,
  relative worst-case retention, and a new guarantee would need to be
  distinguished carefully.
- [Dsilva et al.: Parsimonious Representation of Nonlinear Dynamical Systems Through Manifold Learning](https://arxiv.org/abs/1505.06118).
  Repeated eigendirections and regression-based removal precede this project.
- [Zollikofer et al.: Beyond Pairwise Correlations: Higher-Order Redundancies in Self-Supervised Representation Learning](https://arxiv.org/abs/2412.01926).
  SSLPM directly studies nonlinear predictability minimization.
- [Dubois et al., NeurIPS 2022: Improving Self-Supervised Learning by Characterizing Idealized Representations](https://proceedings.neurips.cc/paper_files/paper/2022/hash/494f876fad056843f310ad647274dd99-Abstract-Conference.html).
  Task-family and probe-family guarantees already exist; their
  augmentation-invariant task assumption matters for our noisy-bit example.
- [Dai, Li, and Schuurmans: Spectral Ghost in Representation Learning](https://arxiv.org/abs/2601.20154).
  A broad spectral interpretation of representation learning is not new.
- [Max-Sliced Wasserstein, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Deshpande_Max-Sliced_Wasserstein_Distance_and_Its_Use_for_GANs_CVPR_2019_paper.html)
  and [Distributional Sliced-Wasserstein, ICLR 2021](https://openreview.net/pdf?id=QYjO70ACDK).
  Choosing informative nonuniform projection directions is established.

This was a targeted literature audit, not an exhaustive novelty search.
