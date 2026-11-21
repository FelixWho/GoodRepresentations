# Interaction accessibility: a finite-sample result and a fitted experiment

## Decision

Keep this direction as a controlled test of whether factor alignment makes interactions cheaper to learn. There is now an explicit finite-sample separation, an actual training experiment, and an exact negative control. This does **not** show that an unchanged dense predictor benefits from rotating a representation, nor that any JEPA regularizer learns the required axes.

The useful next question is: **Can an objective using the pretraining observations recover coordinates that reduce the downstream labels needed for previously unseen interactions?** The existing experiment isolates the downstream part. An end-to-end recovery experiment remains to be done.

## Model and fairness conditions

Let total latent dimension be d, and put p=d−1. We observe

\[
G\sim N(0,1),\qquad V\sim N(0,I_p),\qquad
Y=G b^\top V+\epsilon,\qquad\epsilon\sim N(0,1),
\]

with all random quantities on the right independent, except through the stated target. Both learners know which coordinate is G. The target has signal variance one and noise variance one.

The aligned representation has an unknown signed-coordinate target, b∈{±e₁,…,±eₚ}. Rotating only V by an unknown orthogonal Q gives the same information and the same label, with target coefficient Qb. Across unknown Q, this is the entire unit sphere. The learner is told the structural class, but is not told b, its support, its sign, or Q. It is not given paired aligned and rotated representations.

Define the quadratic features Φ=GV. Their population covariance is Iₚ. Thus the population excess mean-squared prediction error of a fitted coefficient is exactly

\[
R(\widehat b,b)=\mathbb E_{G,V}[\{G(\widehat b-b)^\top V\}^2]
=\|\widehat b-b\|_2^2.
\]

Reported errors exclude the irreducible observation-noise variance of one. Total prediction MSE against a new noisy Y is the reported number plus one.

The unknown-rotation class has more possible parameters because alignment supplies a coordinate-sparsity prior. This is precisely the proposed benefit of representation structure. It is not an information loss caused by the rotation.

## A finite-sample theorem with constants

### Aligned upper bound

Consider the signed dictionary maximum-likelihood estimator

\[
\widehat b\in\arg\min_{\beta\in\{\pm e_1,\ldots,\pm e_p\}}
\sum_{r=1}^n(Y_r-G_r\beta^\top V_r)^2.
\]

This estimator knows the coefficient magnitude is one. It is distinct from the one-term least-squares estimator used as the main empirical curve below, which estimates the magnitude from data.

Set

\[
q=\mathbb E_{H\sim N(0,1)}(1+H^2/2)^{-1/2}
=0.8598866396410088,
\]

\[
q_{\rm sign}=\mathbb E_{H\sim N(0,1)}(1+H^2)^{-1/2}
=0.789639959235657.
\]

For every true signed coordinate b,

\[
\Pr(\widehat b\ne b)\le\min\{1,(2p-1)q^n\},
\]

and

\[
\boxed{\mathbb E R(\widehat b,b)
\le\min\{4,\;4(p-1)q^n+4q_{\rm sign}^n\}.}
\]

In particular, n≥log((2p−1)/δ)/(−log q) suffices for exact recovery with probability at least 1−δ. Fixed-confidence label complexity is logarithmic in p. This does not make the computation logarithmic: exhaustive scoring takes O(np) time.

**Proof.** Write X for the n×p feature matrix and Δ=b′−b. Conditional on X, the event that a false b′ scores at least as well as b requires

\[
2\epsilon^\top X\Delta\ge\|X\Delta\|^2.
\]

The conditional Gaussian tail is at most exp(−‖XΔ‖²/8). For one row, VᵀΔ is a centered Gaussian of variance ‖Δ‖², independent of G. Integrating first over V and then over G gives

\[
\mathbb E\exp[-(GV^\top\Delta)^2/8]
=\mathbb E_G(1+\|\Delta\|^2G^2/4)^{-1/2}.
\]

Independent rows raise this quantity to the nth power. There are 2(p−1) wrong-coordinate candidates, each at squared distance 2, and one opposite-sign candidate at squared distance 4. A union bound proves the recovery bound; summing each candidate's error probability times its squared distance proves the expected-risk bound. The constants are for unit Gaussian label noise; they change with signal-to-noise ratio.

### Unknown-rotation lower bound

Allow arbitrary readout algorithms, knowledge that ‖b‖=1, and unlimited independent unlabeled (G,V) samples. Then

\[
\boxed{
\inf_{\widehat f}\sup_{\|b\|=1}
\mathbb E R(\widehat f,b)\ge(1-n/p)_+.
}
\]

The same lower bound holds for average risk under uniform random b on the sphere, not only worst-case risk. Consequently, reducing expected excess MSE below a fixed r<1 requires n≥(1−r)p. This establishes a linear-in-d label requirement for this class in the low-sample regime.

**Proof.** Give the learner noiseless labels, which only makes the problem easier. The matrix X has rank min(n,p) almost surely. For n<p, Xb reveals the projection of b onto an n-dimensional row space, and reveals no direction of its residual in the orthogonal complement. Under a uniform-sphere prior on b, the posterior mean is its revealed projection. The expected residual squared norm is (p−n)/p. This is the optimal Bayes squared-error risk. The minimax risk is at least Bayes risk, and adding independent label noise cannot improve it.

This also covers nonlinear prediction functions: {GVⱼ} are orthonormal in population L². Projecting any square-integrable predictor onto their span cannot increase its squared error against a target in that span. Thus no additional nonlinear prediction terms avoid the coefficient lower bound.

This particular lower bound becomes zero once n≥p. It is not a precise noisy risk curve in that regime, and must not be described as proving that the implemented ridge baseline is optimal.

### Concrete finite separations

| Dimension d | Labels n | Aligned signed-dictionary expected MSE, upper bound | Unknown-rotation average/minimax MSE, lower bound |
|---|---:|---:|---:|
| 64 | 48 | 0.17691 | 0.23810 |
| 128 | 52 | 0.19652 | 0.59055 |
| 1024 | 66 | 0.19259 | 0.93548 |

These are numerical evaluations of the proved bounds, not fitted experimental results. They compare the same target norm, noise level, and known first factor.

## Actual fitted experiment

Run `python analysis/interaction_label_efficiency/finite_sample_check.py` from the workspace root. The script uses NumPy, SciPy, Matplotlib, and optionally threadpoolctl. The completed run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8.

Settings:

- Seed: 2026112102.
- d∈{16,32,64}; n∈{16,24,32,48,64,96,128,192,256,384,512}.
- 100 independent repetitions per dimension; 3,300 scored (dimension, sample-size, repetition) settings.
- A fresh Haar rotation, signed target coordinate, Gaussian design, and Gaussian label noise per repetition. The first n rows of a common 512-row sample are used at each sample size, so points along a repetition's learning curve are correlated.
- Exactly the same examples and labels before and after rotation: X′=XQᵀ and b′=Qb. No target coefficients are supplied to any fitting or hyperparameter-selection procedure.
- Exact population risk ‖b̂−b‖² is evaluated after fitting, eliminating test-set Monte Carlo error.
- Dispersion is over repetitions. Shaded intervals are mean ±1.96 Monte Carlo standard errors, approximate intervals for the simulation mean. JSON also records standard deviation, median, and 90th percentile; these are not confidence intervals for a particular trained model.

Learners:

1. **One-term least squares:** select j maximizing (XⱼᵀY)²/‖Xⱼ‖², then fit its scalar coefficient by least squares. No tuning parameter; fitted independently in both coordinates. This is exact empirical risk minimization over all one-coordinate linear predictors on Φ.
2. **Signed dictionary ML:** choose the best ±eⱼ. This implements the theorem's more informative known-magnitude model, and is reported separately in the JSON.
3. **Dense ridge:** five-fold CV over the fixed isotropic grid λ=(p/n){0.01,0.03,0.1,0.3,1,3,10,30}, then refit all data. Folds are identical across rotations. The objective normalizes training squared loss by the number of training rows. The grid depends on p and n, never on b.

### Main numerical result

d=64; each entry below is mean excess prediction MSE ±1.96 Monte Carlo SE.

| Labels | Aligned one-term LS | Rotated one-term LS | Dense CV ridge, either representation |
|---:|---:|---:|---:|
| 32 | 0.17942 ± 0.08983 | 1.58837 ± 0.11712 | 0.97370 ± 0.04940 |
| 48 | 0.01826 ± 0.00554 | 1.37851 ± 0.07294 | 0.85977 ± 0.03023 |
| 64 | 0.01635 ± 0.00461 | 1.25263 ± 0.05327 | 0.78433 ± 0.02279 |
| 128 | 0.00882 ± 0.00271 | 1.06295 ± 0.02655 | 0.56117 ± 0.02317 |
| 256 | 0.00492 ± 0.00124 | 0.96993 | 0.31650 |
| 512 | 0.00238 ± 0.00057 | 0.93825 | 0.15296 |

All dispersions, all dimensions, and intermediate sample sizes are in `results.json`; the last two rows omit two interval columns only for compactness. At n=32 the aligned LS mean is driven by occasional support-selection failures: its median risk is 0.01039 and 90th percentile is 1.14649. At n=48 these become 0.00892 and 0.04273. This explains the sharp drop without treating a smooth-looking learning curve as evidence of a uniform guarantee.

The theorem's signed dictionary learner is a separate curve: at d=64,n=32 it selects the exact signed coordinate in 92/100 repetitions and has mean risk 0.16; at n=64 it succeeds in all 100 repetitions. Zero observed risk in 100 finite trials does not imply zero population failure probability.

### Exact dense negative control

For any fixed λ>0,

\[
\widehat b_\lambda(XQ^\top,Y)=Q\widehat b_\lambda(X,Y).
\]

Every validation prediction, hence every CV score and selected λ, is also unchanged when folds and grid agree. This identity is stronger than comparing average test errors from separate random runs.

The experiment independently fitted both coordinate systems for the first three repetitions of every (d,n), giving 99 checks. All selected λ values agreed. Maximum discrepancies:

| Quantity | Largest discrepancy |
|---|---:|
| Coefficient equivariance error | 8.20×10⁻¹⁴ |
| Training prediction difference | 1.25×10⁻¹³ |
| Population risk difference | 1.73×10⁻¹⁴ |

The dense learner's substantial finite-sample risk is unchanged by alignment. The sparse learner uses the additional structural prior and benefits. Rotated one-term LS eventually approaches its nonzero approximation floor, 1−maxⱼbⱼ². These are different effects and should not be conflated.

Dense ridge is a reasonable implemented control, not a certified optimal estimator. The lower bound supports an algorithm-independent part of the gap for n<p; the full measured gap to ridge is not itself a theorem.

## Imperfect alignment: an extension worth retaining

The signed-coordinate theorem is deliberately narrow. A useful next statement handles a nearly aligned Gaussian representation and unknown interaction pair.

Let U be standard Gaussian and use the full orthonormal quadratic Hermite dictionary: UᵢUⱼ for i<j and (Uᵢ²−1)/√2 for diagonal terms. There are M=d(d+1)/2 features. A unit-variance product of two orthogonal Gaussian factors has coefficient vector c with ‖c‖=1.

Assume one coefficient carries at least 1−η energy, so cⱼ*²≥1−η. For η<1/2, its absolute-value gap over every competing coefficient is at least

\[
g\ge\sqrt{1-\eta}-\sqrt\eta.
\]

If all coefficient estimates have error at most ε<g/2, selecting the largest absolute estimated coefficient selects j*, and the resulting one-term population risk is at most

\[
\boxed{R\le\eta+\epsilon^2.}
\]

This follows directly from orthonormality: omitted coefficients cost at most η, and the selected coefficient's estimation error costs at most ε².

There is a simple finite-confidence estimator. For target f equal to a product of independent standard Gaussian factors, Ef⁴=9. Every dictionary feature ψ has Eψ⁴≤15. With independent label noise of variance one,

\[
\operatorname{Var}(Y\psi)\le\sqrt{9\cdot15}+1<13.
\]

Estimate each cⱼ=E[Yψⱼ] by the median of means. Blocks of size at least ⌈52/ε²⌉ have failure probability at most 1/4 by Chebyshev. At least ⌈8 log(M/δ)⌉ independent blocks, chosen odd if needed, give simultaneous error at most ε with probability at least 1−δ by Hoeffding and a union bound. Thus a conservative explicit sufficient label count is the product of those two block counts. This bound is loose but avoids silently assuming Gaussian tails for fourth-degree products.

For a nearly aligned orthogonal mixing, the earlier deterministic bound

\[
\mathbb E[(U_iU_j-Z_iZ_j)^2]
\le2\{\mathbb E(U_i-Z_i)^2+\mathbb E(U_j-Z_j)^2\}
\]

upper-bounds the best one-feature residual, and therefore supplies a sufficient η. Signs and permutation must be aligned first. This connects representation-recovery error to a measurable downstream approximation floor, then separates that floor from finite-label error.

**An explicit evaluation-only bridge.** Suppose the recovered axes retain a residual rotation θ inside the two true interacting factors:

\[
U_i=\cos\theta\,Z_i+\sin\theta\,Z_j,\qquad
U_j=-\sin\theta\,Z_i+\cos\theta\,Z_j.
\]

Then the interaction is exactly

\[
Z_iZ_j=\cos(2\theta)U_iU_j+
\tfrac12\sin(2\theta)(U_i^2-U_j^2).
\]

The best scalar multiple of the recovered product UᵢUⱼ therefore has residual risk η=sin²(2θ). The normalized quadratic coefficients are cos(2θ), sin(2θ)/√2, and −sin(2θ)/√2. At residual angles 5°, 10°, and 15°, the one-product approximation floors are respectively 0.03015, 0.11698, and 0.25. An unrestricted quadratic readout has zero approximation error throughout. This calculation needs no training or labels; it is an evaluation diagnostic for an axis-recovery method, and it exposes how modest axis error can matter more for interactions than for individual factor readouts. Finite-label sparse learning then pays this floor plus estimation error as above. These angles are an illustrative calculation, not measured outputs of DSReg or a new trained recovery method.

## What unlabeled data can and cannot fix

For isotropic Gaussian factors, the marginal distribution of U is identical for every orthogonal rotation. Unlimited independent unlabeled embeddings alone cannot identify Q. The lower bound therefore persists even with unlimited such samples. This makes axis recovery from the original pretraining observations a meaningful source of extra information: an objective using paired X and U, structural observation features, interventions, or suitable temporal structure is solving a different, potentially identifiable problem.

For independent non-Gaussian factors, the claim changes: higher-order marginal statistics may identify the rotation, as in linear ICA. It would be incorrect to carry the Gaussian unlabeled-data impossibility over unchanged. Off-diagonal product features of independent centered standardized non-Gaussian factors remain orthonormal, so robust sparse-readout upper bounds can survive with suitable moments; diagonal feature normalization and moment assumptions need to be adjusted.

With correlated factors, the product-feature Gram matrix is no longer the identity. Correlation ranking can select the wrong interaction because other features share signal. A worthwhile narrow extension assumes a well-conditioned Gram matrix on sparse supports and uses sparse regression with that geometry. An unrestricted claim about correlated latents is not justified by the present calculation.

## Prior-work boundary

[Lachapelle et al., ICML 2023, *Synergies between Disentanglement and Sparsity*](https://proceedings.mlr.press/v202/lachapelle23a.html) already develop the combination of disentangled representations and sparse task predictors. Their Proposition 2.2 also gives invariance of unrestricted MLE to linearly equivalent representations. Thus neither the generic sparsity benefit nor the need for an invariant dense control is a new research claim.

[Yang, Shen, and Sanghavi, NeurIPS 2019, *Interaction Hard Thresholding*](https://proceedings.neurips.cc/paper/2019/hash/3c7417b8df0daf23f39f445e740c7a43-Abstract.html) already study sparse quadratic regression, including efficient algorithms under sparse-recovery assumptions. Logarithmic dimension dependence from a sparse interaction class is not new by itself.

The justified contribution here is a transparent Gaussian interaction benchmark, explicit finite separation, and a precise bridge from approximate representation alignment to interaction-readout error. Whether an observation-based JEPA objective can produce the alignment and improve held-out interaction label efficiency remains the promising empirical and theoretical question. This literature check establishes a conservative boundary; it is not an exhaustive proof of novelty for a future method.

## Next experiment and failure criteria

Use the same generated observations and train a baseline JEPA/DSReg representation and the proposed observation-based axis-recovery objective. Freeze each representation before drawing downstream labels. Fit both the one-term/pairwise sparse probe and a matched dense quadratic or rank-two probe. Hold out interaction pairs from any task-based representation training. Report labels-to-risk curves, recovered-axis error, quadratic coefficient energy concentration, and dense rotation-null checks.

If alignment improves but held-out sparse interaction learning does not, the proposed accessibility mechanism fails in that setting. If a dense probe improves under a pure orthogonal rotation with matched training and isotropic regularization, the comparison is not implementing its claimed null. If useful gains require training on the downstream interaction labels themselves, the method has not demonstrated label-free pretraining recovery.

Label savings and compute savings are separate. Scanning the known-first-factor dictionary costs O(nd); scanning all pairs naively costs O(nd²). Likewise, an amortization claim across many tasks must allow a competing multitask learner to use those tasks to identify a shared basis. One cannot multiply a single-task lower bound by the number of tasks without modeling this shared information.

## Files

- `finite_sample_check.py`: complete fitting and theoretical-bound computation.
- `results.json`: all summary metrics, dispersion, finite bounds, and invariance checks.
- `learning_curves.png`: fitted learning curves and exact lower bound.

No JEPA training or end-to-end axis recovery was performed in this experiment.
