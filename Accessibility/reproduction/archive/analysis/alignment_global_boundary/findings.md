# Direction A continuation: objective choice, accessibility, and a repair

Date: 2026-11-21. These are analytic results and deterministic numerical checks,
not neural training results. The original trace-alignment global phase boundary
is still open in the interval described below. The stronger progress is a
comparison of objectives and an exact global guarantee for a classical log-det
objective combined with Gaussian outputs.

## 1. Setup

Let `(X,Y)` be jointly Gaussian in `R^d x R^d`, with zero means, identity
marginal covariance, and cross-covariance

\[
D=\operatorname{diag}(\rho_1,\ldots,\rho_d),\qquad 0<\rho_i<1.
\]

The views can be static augmentations of shared content:
`X_i=sqrt(rho_i) S_i+sqrt(1-rho_i) epsilon_i` and an independent second
augmentation `Y_i`, with all primitives independent standard normal. An
invertible observation rendering can be absorbed into the encoder. No factor
labels, interventions, time series, or masks enter the objectives.

For a shared encoder `f`, write `U=f(X)`, `V=f(Y)`, and
`C_f=E[UV^T]`. The principal theorem imposes the population condition
`U,V ~ N(0,I_d)` on the entire output vector, not merely on each coordinate.

The reversible conditional-expectation operator is

\[
Th(x)=\mathbb E[h(Y)\mid X=x].
\]

The normalized Hermite products are its orthonormal eigenbasis, with
`T H_alpha = rho^alpha H_alpha`. Every eigenvalue is positive; on centered
functions the operator norm is `rho_max<1`.

## 2. A proved repair: Gaussian log-det information has only linear optima

Consider the familiar Gaussian mutual-information score

\[
J_{\log}(f,g)=-\tfrac12\log\det(I-CC^\top),\qquad
C=\mathbb E[f(X)g(Y)^\top],
\]

with `f(X),g(Y) ~ N(0,I_d)`. The same-encoder version is the special case `g=f`.

**Theorem.** For arbitrary measurable deterministic encoders of the matched
dimension `d`, every population global maximizer is

\[
f(x)=Qx,\qquad g(y)=Ry\quad\text{a.s.},\qquad Q,R\in O(d).
\]

The maximum is `I(X;Y)=-1/2 sum_i log(1-rho_i^2)`. There is no requirement
`rho_min>rho_max^2`, and the result allows arbitrarily unequal positive
correlations. For a shared encoder the conclusion is `f(x)=Qx`.

### Proof

**Step 1: the upper bound and equality conditions.** Let `P` be the joint law
of `(U,V)` and `G_C` the centered Gaussian with block covariance
`[[I,C],[C^T,I]]`. Since both marginals are standard Gaussian,

\[
I(U;V)-J_{\log}(C)=D_{\rm KL}(P\Vert G_C)\ge0.
\]

The block covariance is positive definite. Otherwise a nonconstant linear
functional of `U` equals one of `V` almost surely, giving infinite MI, which
contradicts data processing from the finite `I(X;Y)`. Hence

\[
J_{\log}(C)\le I(U;V)\le I(X;Y).
\]

Linear orthogonal encoders attain equality. Any global maximizer therefore
preserves all source-view MI and has a jointly Gaussian output pair.

**Step 2: equality forces invertibility almost surely.** Since

\[
I(U;V)\le I(U;Y)\le I(X;Y),
\]

both inequalities are equalities. The chain rule gives
`I(X;Y|U)=0`. Because `U` is a deterministic function of `X`,

\[
DX=\mathbb E[Y\mid X]
   =\mathbb E[Y\mid X,U]
   =\mathbb E[Y\mid U].
\]

All `rho_i` are nonzero, so `X` is measurable with respect to `U`. Likewise,
`Y` is measurable with respect to `V`. Thus each encoder has a measurable
inverse on a set of probability one. Invertibility is a consequence, not an
assumption of the theorem.

**Step 3: joint Gaussianity gives finite spectral subspaces.** Conditional
expectations for the jointly Gaussian output pair, together with the inverse
just established, yield

\[
Tg=C^\top f,\qquad Tf=Cg,
\]

and therefore `T^2 f=CC^T f`. The matrix `C` is nonsingular: if `C^T w=0`,
then `T(w^T f)=w^T Cg=0`; injectivity of `T` gives `w^T f=0`, contradicting
`Var(w^T f)=||w||^2` unless `w=0`.

Diagonalize `CC^T`. Each rotated coordinate of `f` is a Gaussian random
variable and an eigenfunction of `T^2` with positive eigenvalue `eta`.
Its Hermite expansion is supported only on multi-indices satisfying
`prod_i rho_i^(2 alpha_i)=eta`. This set is finite, since

\[
|\alpha|\le \frac{\log\eta}{2\log\rho_{\max}}.
\]

Each coordinate is consequently a finite polynomial in `X`.

**Step 4: a Gaussian polynomial must be affine.** If a real polynomial has
degree `k>=2`, its leading homogeneous term has magnitude bounded below on an
open cone. On a shell of radius `r` in that cone, its magnitude is at least
`c r^k`, while the Gaussian probability of the shell is at least
`exp(-C r^2)` up to polynomial factors. A Gaussian output tail at that
threshold is at most `exp(-c' r^(2k))`, a contradiction for large `r`.
Thus all coordinates of `f` are affine. Centering and identity covariance
make `f` orthogonal linear. The same argument applies to `g`. QED.

For a shared encoder one can shorten Step 3: `C` is symmetric positive
definite and `Tf=Cf`; diagonalizing `C` immediately gives finite Hermite
eigenspaces. The two-encoder proof above avoids imposing shared weights.

### Meaning for interaction access

At a global optimum every degree-`k` polynomial of the source coordinates is
still a degree-`k` polynomial of the representation. In particular, primitives
have linear readouts and pair products have quadratic readouts. This is a
guarantee about bounded-complexity extraction; it does not identify coordinate
axes individually because the orthogonal ambiguity remains.

For the shared-content model, irreducible noise still exists. For example,
`E[S_i|X]=sqrt(rho_i)X_i` and
`E[S_i S_j|X]=sqrt(rho_i rho_j)X_i X_j` for `i!=j`. Orthogonal encodings
preserve the corresponding optimal linear and quadratic Bayes readouts.

### Equivalent prediction interpretation

With whitened outputs, the best linear predictor has residual covariance

\[
\Sigma_{\rm res}=I-C^\top C.
\]

The log-det score is minus one half the log determinant of that covariance.
It rewards a small volume of linear prediction uncertainty. Replacing this
log determinant by the trace of residual covariance changes the objective and
loses the theorem.

### Exact accounting of what this objective penalizes

For any invertible Gaussian-preserving encoding,

\[
I(X;Y)-J_{\log}(C_f)
=D_{\rm KL}(P_{f(X),f(Y)}\Vert G_{C_f}).
\]

All information is retained; the score falls exactly when the encoding hides
cross-view dependence in non-Gaussian joint structure that covariance cannot
express. This is the relevant distinction between preserving information and
making it easy to use.

## 3. Different predictors select different representations

For whitened outputs, three objectives are easily confused:

| Objective | Score maximized |
|---|---|
| Direct squared alignment | `tr C_f` |
| MSE with an optimal linear predictor | `||C_f||_F^2` |
| MSE with an unrestricted optimal predictor | `E||E[f(Y)|f(X)]||^2` |
| Gaussian log-det score | `-1/2 log det(I-C_f C_f^T)` |

For invertible `f`, the unrestricted predictor score is

\[
J_{\rm Bayes}(f)=\sum_i\|Tf_i\|_2^2
=\sum_i\langle f_i,T^2f_i\rangle.
\]

Since `T_D^2=T_(D^2)`, this is exactly the direct-alignment score evaluated on
an auxiliary Gaussian pair with correlations `rho_i^2`. This auxiliary pair
is an analytic device, not additional training data. A flexible predictor can
undo a representation's warp before predicting its warped target.

### The exact Gaussian-preserving counterexample

Use the complete flow `f_t` generated by

\[
v(x,y)=(-xy,x^2-1).
\]

It is invertible and preserves `N(0,I_2)` exactly. The earlier report proves
completeness and preservation. For source-view correlations `(a,b)` its
cross-covariance is diagonal, and

\[
C_{11}(t)=a+(ab-a)t^2+o(t^2),\qquad
C_{22}(t)=b+2(a^2-b)t^2+o(t^2).
\]

Its four score changes have coefficients

\[
\begin{aligned}
\Delta J_{\rm align}/t^2&=ab+2a^2-a-2b,\\
\Delta J_{\rm linear}/t^2&=2(3a^2b-a^2-2b^2),\\
\Delta J_{\rm Bayes}/t^2&=a^2b^2+2a^4-a^2-2b^2,\\
\Delta J_{\log}/t^2&=\frac{a(ab-a)}{1-a^2}
 +\frac{2b(a^2-b)}{1-b^2}.
\end{aligned}
\]

Meanwhile, total primitive linear-readout MSE is `3t^2+o(t^2)` and pair-product
quadratic-readout MSE is `8t^2+o(t^2)`, even though all source information is
retained.

At `(a,b)=(.9,.1)`:

| Quantity | Coefficient of `t^2` |
|---|---:|
| Direct alignment score | +0.6100 |
| Best linear-predictor score | -1.1740 |
| Best unrestricted-predictor score | +0.4903 |
| Log-det score | -3.69340776 |
| Primitive linear-readout MSE | +3 |
| Product quadratic-readout MSE | +8 |

Thus both direct alignment and fully optimized nonlinear prediction can reward
worse bounded-complexity readout. An optimal linear predictor resists this
particular warp at these correlations. It is not a universal repair: at
`(a,b)=(.99,.7)` the same flow increases its score by `0.19622t^2+o(t^2)`.

For the higher Hermite solenoidal directions
`v_(m,n)=(-H_m(x)H_(n+1)(y),H_(m+1)(x)H_n(y))`, with `m+n>=1`, the
linear-predictor score's second-order coefficient is

\[
2m!n!\left[(n+1)a(a^m b^{n+1}-a)
 +(m+1)b(a^{m+1}b^n-b)\right].
\]

For `n=0,m>=1` it becomes
`2m![(m+2)a^(m+1)b-a^2-(m+1)b^2]`. The direction `m=3` is already improving
at `a=.93,b=.47`, although no `m=1` direction improves for that `a`.
Higher polynomial fields need not have complete flows; cutting off their
Gaussian stream potential gives smooth compactly supported,
Gaussian-divergence-free fields, and preserves any strictly positive second
variation by approximation. The rotation case `m=n=0` has a nonzero first
variation of `C` and is excluded from the displayed predictor formula.

## 4. A universal lower bound: alignment gain costs primitive access

This part needs only centered whitened outputs `Cov(f(X))=I`, not full
Gaussianity or invertibility. Define

\[
G=\operatorname{tr}C_f-\sum_i\rho_i,\qquad
R_i=\inf_{w}\mathbb E[(X_i-w^\top f(X))^2].
\]

Let `M=E[f(X)X^T]` and `e_i=||M e_i||^2`; then `R_i=1-e_i` and
`sum_i R_i=d-||M||_F^2`. A Hermite expansion gives

\[
G=-\sum_i\rho_i R_i+
  \sum_{|\alpha|\ge2}\rho^\alpha\|c_\alpha\|^2.
\]

Nonlinear Hermite energy is `sum_i R_i`, and every nonlinear eigenvalue is at
most `rho_max^2`. Consequently,

\[
\boxed{G\le\sum_i(\rho_{\max}^2-\rho_i)R_i
\le(\rho_{\max}^2-\rho_{\min})\sum_iR_i.}
\]

If alignment loss improves by `Delta_L>0` over the orthogonal-linear baseline,

\[
\sum_iR_i\ge\frac{\Delta_L}
 {2(\rho_{\max}^2-\rho_{\min})}.
\]

The denominator must be positive; otherwise no positive alignment gain is
possible. The exact flow shows this cost can be difficulty of access rather
than information destruction. This bound does not by itself imply a universal
pair-product access bound: some transformations hide odd primitive functions
while preserving even interactions.

## 5. Hard Gaussianity, finite regularization, and scope

The main theorem concerns exact population Gaussian marginals. A finite
SIGReg discrepancy does not automatically supply the KL control used in the
proof. This is a genuine remaining assumption, not an optimization-failure
claim.

There is an exact extension if true marginal KL penalties are available. For
arbitrary centered whitened outputs with suitable densities and finite
entropies, let `delta_U=KL(P_U||N(0,I))` and similarly `delta_V`. Then

\[
I(U;V)=J_{\log}(C)+D_{\rm KL}(P_{UV}\Vert G_C)
 -\delta_U-\delta_V.
\]

Thus the objective `J_log-beta(delta_U+delta_V)` with `beta>=1` has the same
global optimum and the same affine-identification conclusion. Its gap from
the optimum is the sum of lost MI, joint non-Gaussianity, and the excess
marginal penalty. This is a theoretical variant, not a claim that high
dimensional marginal KL is cheaply estimable or interchangeable with SIGReg.

Further boundaries:

- All source correlations must be positive. A factor absent from the relation
  between the views cannot be identified from that relation.
- Correlations equal to one create infinite-information degeneracies and are
  excluded.
- Representation dimension matches the correlated latent dimension.
- The Gaussian latent view model is a substantive assumption. The result does
  not claim affine recovery for arbitrary real-world view distributions.
- A global optimum theorem is not yet a quantitative near-optimum theorem.
  The main follow-up is whether score gap plus Gaussianity error controls
  linear/quadratic readout error, with explicit dependence on weak factors.
- This objective does not certify semantically meaningful coordinate axes.
  It certifies preservation up to a linear change of basis in the stated model.

## 6. What remains open about the original trace objective

For two dimensions with `0<b<=a<1`, the previous work establishes:

- `b>=a^2`: linear encodings are globally optimal.
- `a>1/2` and `b<a(2a-1)/(2-a)`: a Gaussian-preserving nonlinear flow improves
  direct alignment while worsening primitive and product access.
- The latter curve is the exact threshold for a positive second variation
  in Gaussian-divergence-free polynomial tangent directions.

The global interval between these curves has not been closed. Second-order
stationarity must not be described as global optimality. At `a=.9` the open
interval is approximately `[.654545,.81)`.

## 7. Prior-work audit and honest novelty positioning

The log-det score and its MI lower-bound interpretation are established ideas.
The defensible research package is the comparison of objectives, the exact
Gaussian-preserving access tradeoff, and the anisotropic affine guarantee and
its practical approximation boundary. No claim that the score itself is new.

1. **Painsky and Tishby (2017), Gaussian Lower Bound for the Information
   Bottleneck Limit.** Section 3.1 explicitly studies multivariate Gaussian
   outputs and the covariance-based MI lower bound, then seeks transformations
   that expose dependence through second moments. This is direct prior work.
   https://arxiv.org/html/1711.02421v1
   https://arxiv.org/pdf/1711.02421

   A relevant distinction: Section 3.1 then claims equivalence to maximizing
   the sum of canonical correlations, Eq. (5). Our feasible flow increases
   that sum but decreases the correctly signed Gaussian MI score; combined
   with the global affine theorem, it shows these optimization problems need
   not have the same optima under nonlinear multivariate Gaussian-output
   constraints. State the distinction carefully rather than alleging a new
   objective. The displayed determinant ratio also has an apparent sign
   typo in both HTML and PDF. The proof here uses the standard correctly
   signed score, independently derived above.

2. **Cardoso (2003), Dependence, Correlation and Gaussianity in Independent
   Component Analysis.** Information-geometric decompositions connect
   dependence, covariance, and Gaussianity. This is an ancestor of the KL
   identities used here.
   https://www.jmlr.org/papers/v4/cardoso03a.html

3. **Foster and Grassberger (2011), Lower Bounds on Mutual Information.**
   Explicitly corrects claims of a covariance-only MI bound without marginal
   distribution assumptions. Gaussian marginals make the Gaussian lower bound
   valid. This supports taking the Gaussian-output requirement seriously.
   https://arxiv.org/html/1008.0817v1
   https://doi.org/10.1103/PhysRevE.83.010101

4. **Han, Matthes and Shen (AISTATS 2026), Provable Affine Identifiability of
   Nonlinear CCA Under Latent Distributional Priors.** Their canonical-
   correlation-sum objective with whitening uses first-order dominance
   `rho_min>rho_max^2`. Appendix D.4 discusses higher harmonics when dominance
   fails. Our log-det theorem uses the stronger full Gaussian-output condition
   and avoids that ordering condition; those are material differences.
   https://arxiv.org/pdf/2510.04758
   https://proceedings.mlr.press/v300/han26b.html

5. **Parthasarathy (2011/2012), Two Remarks on Normality Preserving Borel
   Automorphisms of R^n.** Normality-preserving maps for a suitable family of
   translated Gaussians must be affine. It provides a classical alternative
   route for the rigidity step once conditional Gaussianity and invertibility
   have been established.
   https://arxiv.org/abs/1111.4804
   https://arxiv.org/pdf/1111.4804

6. **CorInfoMax (ICLR 2022): root agent independently checked.** Its full
   correlation-information score is closely related to log-det MI. Its
   practical approximations and identity-predictor restriction reduce to an
   alignment/covariance loss under fixed Gaussian marginals. The guarantee
   above must be attached to the full objective, not transferred to an
   approximation with a different optimum.

7. **Klindt et al., When Does LeJEPA Learn a World Model?** Appendix F already
   discusses anisotropic harmonic crowding. The contribution here cannot be
   just that observation; exact marginal Gaussianity, invertibility, readout
   costs, predictor comparisons, and objective repair are the useful additions.
   https://arxiv.org/html/2605.26379v2

## 8. Deterministic verification

Run `python analysis/alignment_global_boundary/verify_objective_comparison.py`.
It uses 20-point-per-axis Gauss-Hermite quadrature for the paired views and RK4
with step at most 0.001 for the analytically Gaussian-preserving flow. Readout
errors are evaluated using the inverse flow and exact Hermite feature bases.
Numerical values are corroboration of the analytic results, not their proof.

Files:

- `verify_objective_comparison.py`: reproducible numerical verification.
- `objective_comparison_results.json`: coefficients, cross-covariances, scores,
  readout errors, and numerical Gaussian moment checks.

For `a=.9,b=.1,t=.01`, the numerical time-squared coefficients are about
`.609885` for trace, `-1.173479` for the linear predictor, `-3.690871` for log-det,
`2.999700` for primitive error, and `7.996301` for interaction error, approaching
the analytic limits above. Gaussian mean/covariance/fourth-moment discrepancies
are around numerical precision for these small times. Those checks do not
establish Gaussianity; the vector-field construction does.
