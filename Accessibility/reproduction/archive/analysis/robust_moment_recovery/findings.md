# Improving Hermite moment recovery: controlled result and experiment

## What this establishes

With a **frozen faithful Gaussian representation** `U = QZ`, a scalar observed anchor containing additive nonlinear mechanisms plus arbitrary quadratic interactions can reveal the latent axes. Using several contractions together avoids unlucky single-matrix eigenvalue collisions. Subtracting an independently fitted quadratic polynomial from the anchor removes large sources of sampling variance without changing the identifying population moment.

These are established statistical tools applied to this representation problem. This is an estimator experiment and a conditional accessibility theorem, not a trained JEPA result. Exact Gaussian marginals alone do not establish `U = QZ`; arbitrary nonlinear Gaussian-preserving twists remain outside the result.

## 1. Population model and identifying statistic

Assume

\[
Z\sim\mathcal N(0,I_d),\quad U=QZ,\quad Q\in O(d),
\]
\[
t=\sum_i f_i(Z_i)+p_2(Z)+\xi,\qquad \deg p_2\le2,\qquad E[\xi\mid Z]=0.
\]

Here `t` is one observed scalar projection of a potentially high-dimensional observation. Define

\[
\lambda_i=E[f_i(Z_i)\operatorname{He}_3(Z_i)],
\]
\[
H_3(u)_{ijk}=u_i u_j u_k-u_i\delta_{jk}-u_j\delta_{ik}-u_k\delta_{ij}.
\]

Gaussian Hermite orthogonality gives

\[
T=E[tH_3(U)]=\sum_i\lambda_i q_i^{\otimes3}.
\]

The quadratic interactions vanish. For any contraction `v`,

\[
B_v(u)=(v^Tu)(uu^T-I)-uv^T-vu^T,
\]
\[
M_v=E[tB_v(U)]=Q\operatorname{diag}\{\lambda_i q_i^Tv\}Q^T.
\]

At least `d-1` nonzero coefficients can identify the axes: one remaining zero axis is the orthogonal complement. Two or more zero coefficients leave an unidentifiable subspace. Requiring all coefficients nonzero is a convenient sufficient condition, not a necessary condition.

## 2. Low-degree control variates remove variance without removing signal

For every polynomial `q` of total degree at most two,

\[
E[q(U)H_3(U)]=0.
\]

Therefore `E[(t-q(U))H_3(U)]=T`. Fit `q` on one independent data fold and compute residual moments on the other fold; exchange the folds and average. Each fold estimate is conditionally unbiased. The two fold estimates share fitted data, so a variance calculation cannot treat them as independent without further argument.

The polynomial features used in the experiment are an intercept, `U_i`, `(U_i^2-1)/sqrt(2)`, and `U_i U_j` for `i<j`. They are computed in observed coordinates; no factor labels enter the regression. Ordinary least squares and weighted least squares both preserve the population target under sample splitting.

For one contraction, the conditional per-observation Frobenius variance is

\[
V_v(q)=E[(t-q(U))^2\|B_v(U)\|_F^2]-\|M_v\|_F^2.
\]

For the whole tensor, write `r=||U||^2`. Its variance-optimal polynomial control minimizes weighted squared error with

\[
w(U)=\|H_3(U)\|_F^2=r^3-6r^2+3(d+2)r.
\]

For a family of contraction vectors arranged as the rows of `V`,

\[
w_V(u)=\sum_\ell\|B_{v_\ell}(u)\|_F^2
=\|Vu\|^2(r^2-6r+d+6)+2r\|V\|_F^2.
\]

Thus the weighting is available without materializing a cubic tensor. Population weighted least squares cannot have higher aggregate moment variance than the zero control. Estimated weights and regression coefficients do not guarantee an improvement at every finite sample size. Minimizing aggregate moment variance also need not minimize axis error, because different error directions affect joint diagonalization differently.

**Premise limitation:** estimated whitening or approximate Gaussianity breaks exact polynomial orthogonality. Subtraction can then introduce bias. This experiment uses exact `U=QZ` and does not estimate whitening.

## 3. Multiple contractions and a deterministic recovery bound

With all coordinate contractions `M_k=T[:,:,k]`, the diagonal profile for axis `i` is

\[
d_i=(\lambda_i q_{i1},\ldots,\lambda_i q_{id})=\lambda_i q_i.
\]

The relevant separation is consequently

\[
\Delta_J^2=\min_{i\ne j}\|d_i-d_j\|^2
=\min_{i\ne j}(\lambda_i^2+\lambda_j^2).
\]

This removes the accidental near-collision caused by projecting two profiles onto one random direction. It does not remove small-signal difficulties when several `lambda_i` are small.

Let the stacked moment error be

\[
\eta^2=\sum_k\|\widehat M_k-M_k\|_F^2.
\]

For any fitted orthogonal basis `R`, let its attained empirical residual be

\[
\rho^2=\sum_k\|\operatorname{offdiag}(R^T\widehat M_kR)\|_F^2.
\]

Then there exists a signed permutation matrix `Pi` such that

\[
\boxed{\|R-Q\Pi\|_F^2\le\frac{4(\rho+\eta)^2}{\Delta_J^2}.}
\]

If `R` globally minimizes the empirical joint-diagonalization objective, `rho <= eta`, yielding

\[
\boxed{\min_\Pi\|R-Q\Pi\|_F^2\le\frac{16\eta^2}{\Delta_J^2}.}
\]

The numerical Jacobi algorithm is not claimed to find a global optimum. The first bound applies to its attained residual. Also, `eta` is a theoretical error involving unknown population moments; it needs a valid concentration bound or independent statistical estimate to become an operational confidence bound.

### Proof of the deterministic bound

Put `P=Q^T R`. The ideal joint-diagonalization energy is exactly

\[
J(P)=\frac12\sum_r\sum_{i,j}P_{ir}^2P_{jr}^2\|d_i-d_j\|^2
\ge\frac{\Delta_J^2}{2}\left(d-\sum_{ir}P_{ir}^4\right).
\]

The squared-entry matrix `A=P⊙P` is doubly stochastic. By Birkhoff decomposition,

\[
\max_\pi\sum_i A_{i,\pi(i)}\ge\sum_{ir}A_{ir}^2.
\]

Since `|P_ir| >= P_ir^2`, optimal signed-permutation matching gives

\[
\min_\Pi\|P-\Pi\|_F^2
\le2\left(d-\sum_{ir}P_{ir}^4\right)
\le4J(P)/\Delta_J^2.
\]

Finally, rotation preserves Frobenius norm and removing the diagonal is a contraction, so `sqrt(J(P)) <= rho+eta` by the triangle inequality.

### Translation to accessibility of pair products

After the same signed-permutation alignment, let `A=R^T Q`. For each pair,

\[
E[(\widehat Z_i\widehat Z_j-Z_iZ_j)^2]
=2-2(A_{ii}A_{jj}+A_{ij}A_{ji}).
\]

This is at most `2` times the sum of the two primitive-coordinate MSEs. To see it, put `x=A_ii,y=A_jj`. Unit row norms imply

\[
A_{ij}A_{ji}\ge-\tfrac12[(1-x^2)+(1-y^2)],
\]

so product MSE is at most `4-(x+y)^2 <= 4(2-x-y)`. Averaging over all pairs yields

\[
\boxed{\operatorname{mean}_{i<j}\operatorname{MSE}(\widehat Z_i\widehat Z_j,Z_iZ_j)
\le\frac4d\min_\Pi\|R-Q\Pi\|_F^2
\le\frac{64\eta^2}{d\Delta_J^2}}
\]

for a global empirical minimizer. The result concerns an explicit one-product readout for each interaction, up to the unavoidable signs and permutation. It does not claim arbitrary nonlinear untwisting.

### Fewer contractions

Choose an `r × d` matrix `V` with independent `N(0,1/r)` entries independently of the samples. For

\[
r=O(\epsilon_{JL}^{-2}\log(d/\delta)),
\]

the Johnson–Lindenstrauss bound preserves all `d(d-1)/2` squared profile distances to relative error `epsilon_JL` with probability at least `1-delta`. The new profiles are `V(lambda_i q_i)`. The same theorem therefore applies with separation at least `(1-epsilon_JL)Delta_J^2`, and storage becomes `O(r d^2)` rather than `O(d^3)`. The error `eta` is now the aggregate error of these sketched contractions, not the full tensor error. This is a classical random projection argument, not a new JL result. It has not been benchmarked in this experiment.

## 4. Controlled same-budget comparison

The complete implementation is `compare_estimators.py`; every result is in `comparison_results.json`.

- A frozen teacher representation `U=QZ` is generated with a random orthogonal `Q` from QR decomposition of a Gaussian matrix. It is not learned.
- The code generates `(U,t)` directly. The scalar `t` is **not claimed to be the entire input from which an invertible encoder is learned**. One compatible full observation is `X=(AZ,t)` with a dense invertible matrix `A`; then every factor has the same Jacobian support almost everywhere, `t` is an observed projection, and `U` can be computed from the linear block. That extension is a realizability argument, not an additional executed experiment.
- The observed anchor is `t=sum_i w_i f_i(Z_i) + (3/sqrt(d)) sum_i Z_i Z_(i+1 mod d)`, with `w_i=linspace(1,2.1,d)/sqrt(d/4)`.
- Cubic mechanisms: `f_i(z)=z+beta_i He3(z)`, `beta_i=linspace(.12,.24,d)`. They are strictly increasing, with derivative at least `.28`. The identifying coefficients are `lambda_i=6 w_i beta_i`.
- Nonpolynomial mechanisms: `f_i(z)=z+alpha_i sin(2z)`, `alpha_i=linspace(.2,.4,d)`. They are strictly increasing, with derivative at least `.2`. Here `lambda_i=-8 exp(-2) w_i alpha_i`.
- Main experiment has no additional observation noise. The polynomial cross-interaction strength is deliberately substantial (`3`). A separate robust stress test adds mean-zero noise.
- Dimensions are `d=4,8`; total budgets are `N=2,000,10,000,50,000`; 12 independent random-Q/data repetitions per cell. Master seed `26112173`; scenario seed `master+100000*d+1000*rep+N`.
- Within each cell/repetition, all methods see exactly the same data, representation, anchor, and contraction direction. The two mechanism types also share `Q`, latent samples, and `v` for a given dimension/budget/replicate. The data are **not nested across N**, and `Q` changes across N; budget trends are averages over matched-size random scenarios, not learning curves for one fixed representation.
- Cross-fitting uses two halves. Each sample is used once to evaluate a residual moment and once to fit the other fold's polynomial. The full total `N`, including control fitting, is charged to every residual method.
- Single-contraction methods use one independently sampled unit Gaussian direction. Joint methods use every coordinate contraction.
- Joint diagonalization uses Jacobi rotations with three initializations: identity, eigenvectors of the fixed random contraction, and eigenvectors of the coordinate contraction having the largest observed minimum eigengap. The selected result minimizes empirical joint off-diagonal energy. No factor labels enter this choice. Iterations stop after 80 sweeps or maximum rotation below `1e-9`.
- Ground-truth `Q` enters only final evaluation. Signs/permutations are aligned using the Hungarian algorithm. Pair-product test MSE is calculated analytically from the recovered orthogonal matrix, so it has no extra finite test-set noise. Reported standard errors reflect the 12 random-Q/data repetitions.
- A correctness check on exact population tensors recovered axes to numerical precision for `d=2,4,8`. Explicit tensor and contraction calculations verified both variance-weight identities numerically.

### Results

The table below is generated from the saved experiment output. Entries are mean pair-product MSE across 12 repetitions. Smaller values mean a single coordinate product gives a more accurate latent interaction.

| Mechanism | d | N | Raw single | Raw joint | Residual single | Residual joint | Weighted residual joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| cubic | 4 | 2,000 | 0.58928 | 0.27545 | 0.17570 | 0.03449 | 0.03168 |
| cubic | 4 | 10,000 | 0.37131 | 0.02888 | 0.22124 | 0.00506 | 0.00486 |
| cubic | 4 | 50,000 | 0.25820 | 0.00433 | 0.05059 | 0.00102 | 0.00087 |
| cubic | 8 | 2,000 | 1.14789 | 0.62142 | 0.76717 | 0.06248 | 0.07088 |
| cubic | 8 | 10,000 | 0.75396 | 0.10317 | 0.37287 | 0.01445 | 0.01342 |
| cubic | 8 | 50,000 | 0.43737 | 0.01532 | 0.15703 | 0.00257 | 0.00222 |
| nonpolynomial | 4 | 2,000 | 0.93434 | 0.65414 | 0.24946 | 0.01585 | 0.01007 |
| nonpolynomial | 4 | 10,000 | 0.66810 | 0.43245 | 0.07905 | 0.00180 | 0.00183 |
| nonpolynomial | 4 | 50,000 | 0.45012 | 0.04297 | 0.01262 | 0.00049 | 0.00048 |
| nonpolynomial | 8 | 2,000 | 1.25849 | 1.18659 | 0.76276 | 0.04194 | 0.05628 |
| nonpolynomial | 8 | 10,000 | 1.13971 | 0.76447 | 0.36347 | 0.00666 | 0.00755 |
| nonpolynomial | 8 | 50,000 | 0.93524 | 0.18456 | 0.16615 | 0.00130 | 0.00129 |

At `d=8,N=10,000`, the cubic setting gives raw single `.754 ± .048`, raw joint `.103 ± .017`, ordinary residual single `.373 ± .043`, ordinary residual joint `.01445 ± .00162`, and weighted residual joint `.01342 ± .00124` (mean ± standard error). The nonpolynomial setting gives `1.140 ± .035`, `.764 ± .054`, `.363 ± .073`, `.00666 ± .00062`, and `.00755 ± .00057`, respectively.

The substantial improvement requires both operations: removing low-degree sampling noise and avoiding a single projection's small eigengap. Weighted residualization is not uniformly better than ordinary residualization; it can lower tensor estimation error while giving worse axis estimates. No hyperparameter was chosen by these evaluation outcomes.

## 5. Robustness option and its exact scope

For a fixed independently fitted control `q`, vectorize the contracted per-sample moments. Suppose only that the sum of their coordinate variances is finite, denoted `V(q)`. Split held-out data into `B` equal-sized blocks and take the coordinatewise median of block means. With `p` stored coordinates and an odd `B >= 8 log(p/delta)`, a coordinatewise Chebyshev bound plus a binomial tail and union bound gives, with probability at least `1-delta`,

\[
\eta^2\le4B V(q)/n_{\rm used},
\]

where `n_used=B floor(n/B)`. Explanation: each block coordinate is within `2 sigma_j/sqrt(block_size)` with probability at least `3/4`, and the chance that half the blocks fail is at most `exp(-B/8)`. Summing squared coordinate bounds gives the result. Using every symmetric entry as a stored coordinate is allowed; correlations between coordinates do not invalidate the union bound. Apply this to each cross-fit half with failure budget `delta/2` and combine by the triangle inequality.

This is a conservative finite-variance guarantee, not a statement that a median estimator always improves finite-sample error. Its finite-sample expectation need not equal `T`. In particular, do not substitute a median-of-means estimator into an allegedly unbiased cross-inner-product diagnostic without addressing that bias. The fixed 11-block stress experiment below is a practical ablation; 11 blocks do not meet the conservative uniform high-confidence bound for all 512 tensor entries at conventional delta.

A second prespecified comparison used `d=8,N=10,000`, 12 repetitions, the nonpolynomial mechanisms, and the same interaction strength. The scalar anchor alone received independent mean-zero noise. The robust method used 11 blocks within each cross-fit evaluation half, took coordinatewise medians of the block tensors, then averaged the two fold tensors. Every method received the same total data budget. Seeds and all records are in `robust_stress_test.py` and `robust_stress_results.json`.

| Added anchor noise | Raw joint | Residual joint | Residual median-of-means joint |
|---|---:|---:|---:|
| None | 0.85999 ± 0.04687 | 0.00750 ± 0.00051 | 0.01283 ± 0.00103 |
| Student t, 3 degrees of freedom | 0.89789 ± 0.04490 | 0.05823 ± 0.01176 | 0.08620 ± 0.01862 |
| 250 G with probability .0002, otherwise 0 | 0.93590 ± 0.05662 | 0.22740 ± 0.07018 | 0.02050 ± 0.00370 |
| 100 G with probability .001, otherwise 0 | 0.83846 ± 0.05041 | 0.17050 ± 0.04270 | 0.02845 ± 0.00574 |

`G` is an independent standard Gaussian. Entries are mean pair-product MSE ± standard error. Median-of-means helps substantially with rare, very large independent errors, but is worse in the clean and Student-t settings at this budget. It should be treated as a robustness option, not a universal replacement for ordinary residual moments. The spike stress test is deliberately severe and does not establish that realistic JEPA observation noise has this distribution.

## 6. Zero averaged cubic coefficient is a real blind spot

Nonzero local third derivatives do not imply a nonzero averaged third Hermite coefficient. A particularly clean counterexample is

\[
f(z)=z+\beta\operatorname{He}_5(z),\qquad 0<\beta<1/30.
\]

Since `He5'=5 He4` and `min He4=-6`, the map is strictly increasing. Yet its Hermite coefficients at orders `2,3,4` all vanish. A fifth-order statistic sees the mechanism; a cubic or cubic-plus-fourth method does not.

For any fixed finite cutoff `K`, take an odd `m>K` and sufficiently small positive `beta` in `z+beta He_m(z)`. The derivative remains positive because the even polynomial `He_(m-1)` is bounded below. All Hermite coefficients at orders `2,...,K` vanish. Thus a fixed finite moment stack does not identify arbitrary nonlinear monotone mechanisms. Some nonzero-coefficient or smoothness/energy assumption is necessary.

Higher order moments are therefore a conditional extension with worsening variance, not a universal cure. Arbitrary weighted moments can destroy the diagonal structure or reintroduce quadratic-interaction contamination; any weighted extension needs a new orthogonality calculation.

## 7. Validation and prior work

A single fitted symmetric matrix always diagonalizes and supplies no meaningful model check. The empirical estimator fits all coordinate contractions. The root investigation separately develops a genuinely independent held-out contraction residual and its connection to mixed cubic energy. Even perfect fit of every third-order contraction only certifies the cubic component: degree-four and higher mixed mechanisms can be invisible. A successful cubic test does not establish global compositionality.

Core algorithmic ingredients are established:

- Cardoso and Souloumiac, **Jacobi Angles for Simultaneous Diagonalization** (1996), SIAM Journal on Matrix Analysis and Applications 17(1):161–164. https://epubs.siam.org/doi/10.1137/S0895479893259546 . Author's joint-diagonalization page also lists Cardoso's 1994 perturbation report: https://www2.iap.fr/users/cardoso/jointdiag.html .
- Dasgupta and Gupta, **An Elementary Proof of a Theorem of Johnson and Lindenstrauss**, https://cseweb.ucsd.edu/~dasgupta/papers/jl.pdf . Standard random-projection distance preservation supports the sketched-contraction extension.
- Fox and Ökten, **Polynomial Chaos as a Control Variate Method** (2021), SIAM Journal on Scientific Computing 43(3):A2268–A2294. https://epubs.siam.org/doi/10.1137/20M1336515 . Polynomial control variates are not new.
- Janzamin, Sedghi, and Anandkumar, **Beating the Perils of Non-Convexity: Guaranteed Training of Neural Networks Using Tensor Methods** (NN-LIFT, 2015), https://arxiv.org/abs/1506.08473 . Their score-function tensors identify hidden ridge directions; this is closely related to the present population moment calculation.
- **Interaction Asymmetry** https://arxiv.org/pdf/2411.07784 and DSReg https://arxiv.org/pdf/2610.09457 are important neighboring structural-identifiability references. DSReg's Appendix B discusses joint diagonalization of Jacobian Gram matrices as an alternative. Do not present joint diagonalization itself as a new alternative discovered here.

The useful research claim is narrower: under a faithful Gaussian-coordinate premise, observable higher-order structure can make specific interactions accessible with cheap products even when factor supports coincide, and the statistical cost can be analyzed and materially reduced. The unresolved transfer question is whether representations learned by realistic JEPA objectives satisfy the needed faithful-coordinate and anchor assumptions closely enough for this method to help.
