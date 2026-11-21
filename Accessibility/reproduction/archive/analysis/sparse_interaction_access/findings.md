# Direction B: sparse interaction accessibility

## Verdict and scope

Keep this direction as a low-cost, rigorous extension. The question is whether disentanglement reduces the coordinates, coefficients, and labeled examples required to extract interactions. The benefit requires a coordinate-sparsity assumption in the task family and downstream interface. It is not a universal advantage of disentanglement and does not establish arbitrary compositional generalization.

Throughout the exact calculations, Z ~ N(0,I_d), U=QZ with Q orthogonal, and the target is Y=Z_i Z_j for distinct i,j. DSReg can supply a signed-permutation-aligned representation only under its own faithful representation, Structural Diversity, and Functional No-Cancellation assumptions. This investigation does not establish that static augmented-view training always supplies its h=QZ premise.

## Exact sparse quadratic formula

Let a=Qe_i and b=Qe_j. Then Y=(a^T U)(b^T U), with a,b orthonormal. In the Gaussian-orthonormal quadratic Hermite dictionary

\[
\psi_{kk}(U)=(U_k^2-1)/\sqrt{2},\qquad
\psi_{k\ell}(U)=U_kU_\ell\quad(k<\ell),
\]

the coefficients are

\[
c_{kk}=\sqrt{2}\,a_kb_k,\qquad
c_{k\ell}=a_kb_\ell+a_\ell b_k.
\]

Their squared sum equals one. Ordering their squared magnitudes decreasingly gives the exact best s-term population mean-squared error:

\[
\mathcal R_s=1-\sum_{r=1}^s c_{(r)}^2.
\]

Aligned factors need one product. A generic rotation has all d(d+1)/2 coefficients nonzero almost surely. For a Haar rotation, Gaussian-sphere coordinate concentration gives the high-probability upper bound on energy captured by the best s terms of order s log^2(d/delta)/d^2. This asymptotic bound is conservative; the script computes exact risks for each sampled rotation.

## Exact coordinate-limited formula

For a coordinate subset S, even an arbitrary measurable readout has optimal conditional expectation

\[
\mathbb E[Y\mid U_S]=(a_S^T U_S)(b_S^T U_S)-a_S^T b_S.
\]

Its optimal error is

\[
\mathcal R(S)=1-\bigl(\|a_S\|^2\|b_S\|^2+(a_S^T b_S)^2\bigr).
\]

For Haar Q and a fixed subset of size k, the expected captured variance is

\[
\mathbb E_Q[1-\mathcal R(S)]
=\frac{k[d(k+1)-2]}{d(d-1)(d+2)}.
\]

This follows from moments of a uniform rank-k orthogonal projector. The result concerns a fixed subset; selecting the best subset after seeing Q is stronger. The simulation exhausts all two-coordinate subsets and reports both cases separately.

## Reproducible numerical check

`verify_sparse_interactions.py` uses NumPy RNG seed 8491 and 400 rotations per dimension, in the fixed order 8,16,32,64,128. It obtains a Haar-Stiefel frame from the first two columns of a Gaussian QR factor. Column signs do not affect any reported risk. These are exact population formulas evaluated over random rotations, not regressions fitted on sampled data and not neural-training results.

For d=32:

| Readout | Mean population MSE under rotation | Perfectly aligned factors |
|---|---:|---:|
| Best one-term quadratic | 0.9627213545 | 0 |
| Best four-term quadratic | 0.8863431794 | 0 |
| Best sixteen-term quadratic | 0.7047227114 | 0 |
| Best arbitrary function of the best two coordinates | 0.9408423140 | 0 |
| Unrestricted rank-two quadratic | 0 | 0 |

The fixed two-coordinate risk averaged 0.9941515404; its expectation is 0.9944259962. `results.json` records Monte Carlo standard errors and checks this agreement. It also checks the unit Hermite coefficient energy and rank-two identities.

## Required low-rank null control

The quadratic target matrix M=(ab^T+ba^T)/2 has rank two, so Y=U^T M U can always be represented using O(d) parameters. The generic d^2 monomial count does not imply d^2 intrinsic arithmetic complexity.

An unrestricted bilinear/quadratic head fitted by an orthogonally equivariant procedure has identical predictions after a pure representation rotation, including at finite sample size. Rotate the input and head vectors together. This preserves losses, rotation-invariant penalties, and all predictions. Isotropic initialization with equivariant optimization preserves performance in distribution.

A fair dense ridge control must use orthonormal Hermite features or a symmetric matrix with a Frobenius penalty. Ridge on unscaled monomials weights diagonal and off-diagonal terms differently, potentially producing a spurious rotation benefit.

Therefore DSReg should improve sparse or coordinate-limited heads, while the fair dense and low-rank controls remain unchanged. A change in those controls under an exact pure rotation flags an implementation, regularization, optimizer, or information confound.

## Conditional fixed-accuracy label complexity

This is a derived consequence of established sparse-regression and Fano tools, not a claim of a new general theorem. Noise is independent N(0,1), and the representation is fixed before downstream task labels are seen.

**Aligned class.** The target is one unknown signed product Y=±U_iU_j+epsilon. There are O(d^2) pair/sign hypotheses. Correlations E[Y U_kU_l] are ±1 for the correct pair and zero otherwise. Each correlation summand has variance at most 10. Median-of-means estimation with a union bound therefore identifies the pair/sign at constant confidence from O(log d) labels. This learner explicitly exploits coordinate sparsity.

**Rotated class.** It suffices to consider the subclass Y=U_1 b^T U_{2:d}+epsilon, for arbitrary unit b in R^(d-1). For any b,b', the prediction L2 distance squared is ||b-b'||^2, and the n-sample KL divergence is n||b-b'||^2/2. A constant-separated sphere packing with exp(c d) points and Fano yields Omega(d) samples for fixed sufficiently small excess prediction risk. This lower bound grants the learner the bilinear form and the first relevant coordinate; it is not caused by a d^2-parameter decoder.

The classes differ because alignment makes the coordinate-sparse task prior applicable. An unconstrained rotation-equivariant bilinear algorithm does not gain sample efficiency automatically just because its inputs are aligned.

## Approximate alignment propagation

For U=AZ with A orthogonal after signed-permutation alignment, let delta_i^2=E[(U_i-Z_i)^2]. The exact fixed-coefficient product error is

\[
\mathbb E[(U_iU_j-Z_iZ_j)^2]
=2-2(A_{ii}A_{jj}+A_{ij}A_{ji})
\le 2(\delta_i^2+\delta_j^2).
\]

Averaging over all pairs gives mean pair error at most four times mean primitive error. The script checks this on 80 sets of Givens rotations at d=32, using separate seed 8492. These checks support the algebraic identity; they do not replace its proof. For general approximate non-Gaussian codes, additional moment assumptions are needed.

## Closest prior and novelty positioning

- DSReg already studies sparse use, few-shot primitive readout, control, and editing. Its ideal theorem concerns support count and a thresholded variant, not automatically the practical L1 surrogate. No quadratic/interaction analysis was found in the full paper. Primary: https://arxiv.org/pdf/2610.09457 and https://dsreg.github.io/ .
- Lachapelle et al., ICML 2023, *Synergies between Disentanglement and Sparsity*, already proves unrestricted linear-task fitting invariance and studies sparse task-head benefits. Its theoretical task heads are linear. Primary: https://proceedings.mlr.press/v202/lachapelle23a/lachapelle23a.pdf .
- Yang, Lei, Baker, and Lin, JCP 2016, *Enhancing sparsity of Hermite polynomial expansions by iterative rotations*, directly rotates Gaussian coordinates to sparsify polynomial representations. Its rotation is chosen for observed quantities of interest. Primary: https://www.sciencedirect.com/science/article/abs/pii/S0021999115007780 .
- Yang, Shen, and Sanghavi, NeurIPS 2019, *Interaction Hard Thresholding*, develops efficient sparse quadratic regression and distinguishes sparsity from low rank. Primary: https://papers.nips.cc/paper/2019/file/3c7417b8df0daf23f39f445e740c7a43-Paper.pdf .
- Locatello et al., JMLR 2020, and Nai et al., AAAI 2024, caution against generic downstream/sample-efficiency claims for disentanglement. Primary: https://jmlr.csail.mit.edu/papers/v21/19-976.html and https://arxiv.org/abs/2403.00352 .

The potential contribution is an interaction-specific accessibility and label-complexity characterization for task-independent JEPA unmixing, with fair low-rank controls. It should not be presented as discovering that disentanglement benefits sparse use or that rotations can sparsify polynomial expansions.

## Decisive experiment

Compare oracle Z, Haar QZ, and unsupervised DSReg RQZ at matched information and dimension. Evaluate pairs, sparse sums of pairs, then triples. Use coordinate-limited heads, sparse Hermite heads, dense Hermite ridge, and bilinear/rank-two heads. Sweep coordinate/term budgets and labels. Factor labels are only for evaluation and downstream task probes, never for DSReg fitting.

The predicted signature is improvement in sparse interfaces, with unchanged fair dense/rank-two controls. Repeat with frozen learned JEPA representations, measuring factor recoverability separately. For held-out combinations, separate readout extrapolation from encoder faithfulness: an exactly recovered polynomial extrapolates algebraically, but this does not prove that a trained encoder remains faithful on unseen combinations.
