# Direction C: higher-order observation moments for frozen JEPA representations

## Verdict

There is a concrete, label-free method worth testing: use Gaussian/Hermite cross-moments between the **observations** and a frozen representation to recover factor axes, then measure pair interactions in those axes. It can distinguish factors even when every factor has the same first-order observation footprint, where DSReg's exact support criterion has no identifying signal. The method is a direct adaptation of established Stein/tensor machinery, not a new general identifiability principle. The application, boundary analysis, and controlled interaction-accessibility tests may still be insightful.

The cleanest implementation does not differentiate the neural encoder and does not fit a generative decoder. It requires the conditional premise `U = Q Z`, with Gaussian Z and orthogonal Q. Output Gaussianity alone does not establish that premise.

## Exact model and algorithm

Let Z ~ N(0,I_d), let U = Q Z, and let q_i denote column i of Q. Assume

    X = sum_i g_i(Z_i) + p_2(Z) + xi,

where each g_i is vector valued, p_2 is an arbitrary polynomial of total degree at most two, and E[xi | Z] = 0. The moments below must exist. This includes pairwise interactions of arbitrary strength. Choose a fixed/random observation projection a and set t = a^T X. Define

    lambda_i = E[(a^T g_i(Z_i)) He_3(Z_i)],
    He_3(s) = s^3 - 3s.

Assume lambda_i != 0 for every i. With smooth g_i and suitable integration-by-parts conditions, lambda_i = E[a^T g_i'''(Z_i)]. The Hermite formulation itself does not need derivatives.

The third Hermite tensor is

    H_3(u)_{ijk} = u_i u_j u_k - u_i delta_jk - u_j delta_ik - u_k delta_ij.

Gaussian orthogonality gives

    E[t H_3(U)] = sum_i lambda_i q_i tensor q_i tensor q_i.

All quadratic interactions disappear from this moment. For a fixed random v, contract the last slot:

    M_v = E[t { (v^T U)(U U^T - I) - U v^T - v U^T }]
        = Q diag(lambda_i q_i^T v) Q^T.

For a generic continuously sampled v, the diagonal entries are distinct almost surely: for i != j, lambda_i q_i - lambda_j q_j is nonzero. The eigenvectors of M_v therefore recover Q up to signed permutation. Return Qhat^T U.

This can be estimated in O(N d^2) time and O(d^2) working memory, streaming batches. There is no need to materialize a d^3 tensor. Observation dimension enters through computing a^T X; use a few fixed random projections or selected observed channels.

### Proof of the filtering identity

Under an orthogonal transformation, Hermite tensors rotate tensorially. In the Z basis, any polynomial of degree <= 2 is orthogonal to every third Hermite feature. For a univariate g_i(Z_i), all mixed third-Hermite coefficients vanish by independence and centering. Only coefficient (i,i,i) survives. Rotating back gives the displayed rank-one decomposition.

This proof reveals the useful mechanism: higher-order **within-factor** structure can orient the representation while lower-order **between-factor** interactions remain present.

## Finite perturbation guarantee

Let M_0 be the ideal contracted moment and let its minimum eigenvalue separation be Delta > 0. Suppose

    ||Mhat - M_0||_op <= epsilon < Delta/2.

The perturbation may combine sample error and model misspecification. Davis–Kahan gives, after matching eigenvalue order and signs,

    ||qhat_i - q_i||_2^2 <= 8 epsilon^2 / Delta^2.

Here the factor 2 in the sine-angle bound follows from the perturbed gap being at least Delta/2, and vector squared distance is at most twice squared sine-angle.

Because Qhat is orthogonal and U = QZ, the recovered code is still an orthogonal transformation of Z. For matched recovered factors Zhat_i, Zhat_j, define e_i = E[(Zhat_i-Z_i)^2]. Wick's identity gives

    E[(Zhat_i Zhat_j - Z_i Z_j)^2]
      <= 2(e_i + e_j)
      <= 32 epsilon^2 / Delta^2,  i != j.

Thus matrix-moment estimation error directly bounds the error of a **one-product** readout. This is a sparse-readout gain; dense quadratic expressivity remains rotation invariant.

For independent samples, let Y = t { (v^T U)(U U^T-I) - Uv^T-vU^T }, M=EY, and V=E||Y-M||_F^2 < infinity. The sample mean obeys

    E||Mhat-M||_F^2 = V/N.

Markov and ||.||_op <= ||.||_F imply a simple, conservative bound: with probability at least 1-delta,

    ||Mhat-M||_op <= sqrt(V/(N delta)).

If model contamination changes the population moment by at most eta in operator norm, substitute epsilon = eta + sqrt(V/(N delta)). Sharper concentration is available under tail assumptions; no sharper rate has been established here. Small SIGReg or small L2 encoder error alone does not imply small high-order moment contamination.

## Recovering the pair-interaction graph

Write the cross-factor part of p_2 as sum_{i<j} b_ij Z_i Z_j. In the correctly recovered basis,

    E[X Z_i Z_j] = b_ij.

The graph edge i--j exists precisely when b_ij != 0, modulo signed permutation. This graph describes the assumed observation mechanism, not an unspecified semantic or causal graph. Outside the additive-plus-quadratic model this moment only measures the corresponding quadratic coefficient, and need not detect every interaction.

With approximate axes, Cauchy–Schwarz bounds the coefficient bias by

    ||E[X (Zhat_i Zhat_j-Z_i Z_j)]||
      <= sqrt(E||X||^2) sqrt(E[(Zhat_i Zhat_j-Z_i Z_j)^2]).

Together with an independent held-out moment estimate, this gives a threshold condition for support recovery when the smallest nonzero ||b_ij|| exceeds twice the total estimation/basis error.

## Required anti-bypass checks

1. A single symmetric M_v can ALWAYS be diagonalized. A zero off-diagonal fitting loss alone says nothing about model validity. Fit using some contractions and validate on independent data and different (a,v) contractions. Under the model, all contracted matrices share Q and commute. Failure of simultaneous diagonality falsifies the assumed structure; passing is necessary, not a universal semantic certificate.
2. Exact Gaussian U is not enough: a nonlinear Gaussian-preserving twist need not satisfy U=QZ. The method cannot restore omitted factors or generally undo nonlinear reparameterizations.
3. If all third Hermite coefficients of a factor vanish, that factor is invisible to this construction. An even mechanism may require order four. Purely linear/quadratic mechanisms may supply no third-or-higher orientation signal.
4. Distinct first-order footprints are not required. However, practical DSReg uses an l1 magnitude relaxation; it could sometimes exploit information despite a flat exact support count. Compare to that implementation rather than declaring it must fail.
5. Raw encoder Hessians are not the right object. They depend on input coordinates and off-manifold extension, and piecewise-linear encoders have zero Hessian almost everywhere. The cross-moment construction avoids that particular problem.

## Injective benchmark and honest evaluation

Use f_i(s) = s + beta_i He_3(s), with 0 < beta_i < 1/3. Since f_i'(s) = 1 + 3 beta_i(s^2-1) > 0, each is strictly monotone. Define

    r(Z) = [f_1(Z_1), ..., f_d(Z_d), {gamma_ij Z_i Z_j}],
    X = A r(Z),

with dense full-column-rank A. The observation map is injective. Every generative Jacobian column has the same dense function-support footprint, so DSReg's exact support objective cannot select the factors. A frozen oracle U=QZ supplies the initial test of postprocessing; learned JEPA encoders are a separate experiment.

The third-moment recovery signal does not depend on gamma_ij, but its sample variance generally does. This is a useful prediction to test. Factor labels enter only data generation and evaluation, not projection/rotation selection. All practical hyperparameter selection should use unlabeled held-out moment criteria.

### Reproducible sanity check

`moment_check.py` implements one fixed random contraction in d=4; no label-based selection. `moment_check_results.json` records exact parameters and outputs. The scalar observed anchor is a fixed linear combination of the univariate channels plus two quadratic interactions. It is consistent with a row of the injective full observation model above. This is NOT a learned-JEPA experiment.

Population recovery: MCC = 1; mean pair-product MSE about 2e-16. Population eigengap = 0.1117965.

For gamma=0, raw sample moments give:

| N | MCC | Mean pair-product MSE |
|---:|---:|---:|
| 10,000 | 0.90369 | 0.48629 |
| 100,000 | 0.97947 | 0.10836 |
| 1,000,000 | 0.99577 | 0.02254 |

For gamma=1, the corresponding values are (.88027,.59542), (.99090,.04831), (.99578,.02246). These are one random realization, not confidence intervals or a systematic gamma comparison. The raw estimator has visible variance and eigengap sensitivity.

An exact-population negative control adds epsilon Z_1 Z_2 Z_3 to the anchor. This creates mixed third moments. At epsilon=0/.01/.1/1, the held-out contraction off-diagonal Frobenius residual is approximately 0/.064/.372/.535, while mean pair-product MSE is 0/.0068/.291/.827. A single fitted matrix remains exactly diagonalizable, but the held-out contraction detects the violated structure.

## Closest prior and novelty calibration

- **Janzamin, Sedghi, Anandkumar (2015/2016), NN-LIFT:** the critical cross-score moment E[y S_3(x)] recovers ridge directions via a rank-one tensor decomposition, with perturbation and sample-complexity analysis. This is a direct mathematical ancestor. https://arxiv.org/abs/1506.08473 ; https://arxiv.org/pdf/1506.08473 (root can cite after opening).
- **FEAST (Janzamin et al., 2015):** higher-order score-function features and output cross-moments for discriminative feature extraction. https://proceedings.mlr.press/v44/janzamin2015.html ; https://proceedings.mlr.press/v44/janzamin2015.pdf . In our setting the Gaussian score/Hermite features are known, and the observation provides the output anchor without factor labels.
- **Interaction Asymmetry (Brady et al., ICLR 2025):** exact n=2 model permits within-slot nonlinear functions plus cross-slot quadratic polynomials; higher derivative structure identifies concepts under further assumptions. Theorem 4.3, equation 4.2, and Theorem 4.4 are directly relevant. https://arxiv.org/pdf/2411.07784 . Do not claim the additive-plus-quadratic principle is new.
- **Additive Decoders (Lachapelle et al., NeurIPS 2023):** identifies blocks using additive learned decoders; equivalence between additivity and block-diagonal Hessians is explicit. https://papers.nips.cc/paper_files/paper/2023/file/4ef594af0d9a519db8fb292452c461fa-Paper-Conference.pdf .
- **DSReg (2026):** estimates observation Jacobians with local ridge regression, no global decoder. Identifiability requires distinct function-support footprints plus no cancellation. Appendix B already proposes a joint diagonalization baseline using Jacobian Gram matrices under IMA (orthogonal mechanisms), so generic 'joint diagonalization without decoder' is not new. https://arxiv.org/pdf/2610.09457 . Our higher moments need neither distinct footprints nor orthogonal generator-Jacobian columns, but instead impose higher-order additive structure and Gaussian factors.
- **Leemann et al., UAI 2023:** posthoc DMA/IMA from faithful encoders already resolves linear ambiguity using disjoint/orthogonal Jacobian structure. Faithfulness includes an off-manifold invariance assumption. https://proceedings.mlr.press/v216/leemann23a/leemann23a.pdf .
- **Riemannian ICA (Cunningham, 2026 preprint):** an adjacent geometry route uses a tensor involving the covariant Hessian of log density and Ricci curvature to define local disentanglement in pretrained representations. Requires density/metric information; it is not the same moment method. https://arxiv.org/abs/2605.22531 .

The defensible research question is: **Can existing score/tensor machinery turn Gaussian, linearly faithful JEPA features into reusable factor coordinates and an interaction graph when first-order dependency footprints coincide?** A useful contribution can combine a clean limitation of support-based recovery, a practical moment estimator, and a controlled connection to sparse product readouts. The algebraic tools and much of the identifiability intuition are established; applicability, finite-sample behavior, and learned-JEPA evidence remain to be established.
