# A loss guarantee for interactions absent from the observation model

**Status:** a population proposition derived for this project, using standard
functional ANOVA and Hilbert-space projection tools. It is conditional on an
identified independent-factor coordinate system. Novelty of the general
mathematical ingredients is not claimed.

## Assumptions

Let \(U=(U_1,\ldots,U_d)\sim\bigotimes_i P_i\) be the frozen encoder output.
For each factor let
\(a_i=(a_{i1},\ldots,a_{ir_i})\) be centered, orthonormal functions in
\(L^2(P_i)\), and write \(V_i=\operatorname{span}(a_i)\).

A fixed observed vector \(Y\in\mathbb R^p\) has conditional mean

\[
m(U)=c+\sum_i g_i(U_i)+\sum_{(i,j)\in E}m_{ij}(U_i,U_j),
\qquad
m_{ij,c}(s,t)=a_i(s)^\top B_{ij,c}a_j(t).
\]

The unknown graph \(E\), functions \(a_i\), and coefficients \(B_{ij,c}\)
are not supplied to the learner. The observation error
\(\varepsilon=Y-m(U)\) satisfies \(\mathbb E[\varepsilon\mid U]=0\).
All functions have the square integrability required below.

The learned head has a centered, orthonormal univariate basis \(q_i\) for
each coordinate, and exposes **all** products
\(q_{ir}(U_i)q_{js}(U_j)\). Its observation predictor uses a linear decoder
on these products and a separate additive branch:

\[
\widehat m(U)=\widehat c+\sum_i\widehat g_i(U_i)
+\sum_{i<j}\widehat B_{ij}
  \big(q_i(U_i)\otimes q_j(U_j)\big).
\]

Centering and orthonormality refer to the actual product law, not an
unverified reference law. Let \(Q_i\) project onto
\(\widehat V_i=\operatorname{span}(q_i)\), and \(P_i^V\) onto \(V_i\).

For each node, orient its incident coefficient matrices so its function index
is the row index and define

\[
M_i=\sum_{j:\{i,j\}\in E}\sum_{c=1}^p B_{ij,c}B_{ij,c}^{\top},
\qquad
\gamma_i=\lambda_{\min}(M_i)>0.
\]

No connectedness assumption on \(E\) is made. Each node must have enough
incident signal to make its own \(M_i\) positive definite.

## Proposition

Let

\[
L=\mathbb E\|m(U)-\widehat m(U)\|^2
 =\mathbb E\|Y-\widehat m(U)\|^2-\mathbb E\|\varepsilon\|^2.
\]

For any pair \((i,j)\notin E\) and any unit-norm target
\(f\in V_i\otimes V_j\), the head admits a linear readout with

\[
\boxed{
\inf_w\mathbb E(f(U_i,U_j)-w^\top H(U))^2
\le \min\!\left\{1,\frac{L}{\min(\gamma_i,\gamma_j)}\right\}.
}
\]

An optimal coefficient vector can be chosen with Euclidean norm at most one.
The result therefore applies to the project's readout bound \(\|w\|\le2\).
It is a population approximation result, not a finite-label estimation bound.

## Proof

All centered pairwise function spaces are mutually orthogonal under the
product law, and orthogonal to the additive space. Thus the observation
mean-function error is at least the sum of its pair-component errors.

Consider an observed edge \((i,k)\). Its fitted component belongs to
\(\widehat V_i\otimes\widehat V_k\) in every output coordinate. Projecting
its residual onto the orthogonal complement of \(\widehat V_i\) in the
first mode removes the fitted component and cannot increase the norm. Hence

\[
\|m_{ik}-\widehat m_{ik}\|_{L^2}^2
\ge \|((I-Q_i)\otimes I)m_{ik}\|_{L^2}^2.
\]

Let \(A_i:\mathbb R^{r_i}\to L^2(P_i)\) be the isometry mapping a coefficient
vector to its expansion in \(a_i\). Summing over edges incident to \(i\)
gives

\[
\sum_{k:\{i,k\}\in E}\|m_{ik}-\widehat m_{ik}\|^2
\ge\operatorname{tr}\big((I-Q_i)A_iM_iA_i^*\big)
\ge\gamma_i\|(I-Q_i)P_i^V\|_{\mathrm{op}}^2.
\]

Set \(e_i=\|(I-Q_i)P_i^V\|_{\mathrm{op}}^2\). For an absent edge \((i,j)\),
the observed edges incident to the two endpoints are disjoint. Their two
bounds can therefore be added without double counting:

\[
L\ge\gamma_i e_i+\gamma_j e_j.
\]

The best readout from the \((i,j)\) tensor block is the orthogonal projection
\((Q_i\otimes Q_j)f\). The decomposition

\[
I-Q_i\otimes Q_j=(I-Q_i)\otimes I+Q_i\otimes(I-Q_j)
\]

is a sum of orthogonal projections, giving

\[
\|f-(Q_i\otimes Q_j)f\|^2\le e_i+e_j
\le L/\min(\gamma_i,\gamma_j).
\]

The zero predictor supplies the bound one. The tensor head is orthonormal
under the product law, so Bessel's inequality gives squared optimal coefficient
norm at most \(\|f\|^2=1\). Appending other centered pair blocks and the
primitive coordinates cannot worsen the best prediction error. QED.

## Rank-one formula and sharpness

For scalar \(a_i,q_i\), define
\(\alpha_i=\langle a_i,q_i\rangle^2\) and
\(c_i=\sum_{j:\{i,j\}\in E}\|b_{ij}\|^2\). Then \(\gamma_i=c_i\), and

\[
R_{ij}=1-\alpha_i\alpha_j,
\qquad
L\ge\sum_{(i,j)\in E}\|b_{ij}\|^2(1-\alpha_i\alpha_j).
\]

For an absent edge, choose its weaker endpoint \(i\), recover every other
function exactly, and let
\(q_i=\sqrt{1-t}\,a_i+\sqrt t\,b_i\), where \(b_i\) is a centered unit
function orthogonal to \(a_i\). With optimal observation decoder coefficients,
\(L=c_i t\) and \(R_{ij}=t\). Equality holds in the proposition. The constant
cannot be improved uniformly over the stated model class.

The supplied numerical check attains equality at
\(L=R_{13}=0.13076572063520603\), with \(\min(c_1,c_3)=1\).

## Approximate observation model

If the actual conditional mean is \(m_0+r\), where \(m_0\) satisfies the
structured assumptions and \(\|r\|_{L^2}\le\eta\), let \(L\) denote the
actual mean-function error of the fitted predictor. The triangle inequality
gives \(\|m_0-\widehat m\|\le\sqrt L+\eta\). The same proof therefore gives

\[
R_{ij}\le\min\!\left\{1,
\frac{(\sqrt L+\eta)^2}{\min(\gamma_i,\gamma_j)}\right\}.
\]

This does not eliminate the need to bound model misspecification. In particular,
imperfect disentanglement can invalidate the product-coordinate assumption;
small marginal distribution error alone does not establish the theorem's
premises. If the target itself fails to belong to the recovered tensor spaces,
its approximation error must be added separately.

## A precise bypass counterexample

Take four independent factors and one scalar observation

\[
Y=a_1(U_1)a_2(U_2)+a_3(U_3)a_4(U_4).
\]

A generic one-dimensional head \(H=Y\) has zero observation reconstruction
loss and linear MSE one on \(a_1(U_1)a_3(U_3)\). It can be padded with
additional functions orthogonal to that target without changing the failure.
Thus low pretext error by itself does not imply interaction reuse. The
shared coordinate-specific tensor architecture is essential to this guarantee.

Conversely, the structured architecture has two observed edges covering four
nodes, learns all four scalar response spaces, and exposes the missing pair.
This makes an absent-interaction experiment substantially more informative
than checking whether a head can reconstruct the same interactions used to
train its observation decoder.

## Prior boundary

The proof combines standard orthogonal ANOVA, tensor-product projections,
and a task-diversity condition. Related precedents include learned tensor
bases in ANOVA-TPNN (Park et al., ICML 2025), reconstructive SSL guarantees
(Lee et al., NeurIPS 2021), and full-rank/low-rank reconstruction analyses
(Du and Xiang, CLeaR 2024). The proposed project contribution is the concrete
local observability-to-absent-composition claim, its failure controls, and its
evaluation after unsupervised JEPA factor learning. No exhaustive novelty
claim is made.
