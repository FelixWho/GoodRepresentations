# Reusable interactions: three-seed research campaign

This implements the [new handoff](../../resources/next_campaign_handoff.md). Only the
three-seed smoke campaign is authorized for submission now. Submit and stop;
review the resulting reports before proposing approximately 20 independent worlds.
No automatic expansion, retries with altered hyperparameters, or exclusion of weak seeds.

## Primary question and existing evidence

Do accessible individual factors allow component functions fitted to unlabeled
observations to transfer to interactions absent from those observations? The prior
0.011 / 0.341 / 0.578 unseen-pair results concern **endpoint moments in a fixed
four-tanh bank**, not the freely parameterized neural head. This campaign evaluates
both, with endpoint moments primary for the historical bottleneck comparisons and
neural shared functions primary for learned-versus-fixed comparisons.

Information preservation, axis separation, nonlinear extraction, pair accessibility,
and reusable function learning are separate outcomes. A reconstruction improvement
alone does not establish the last outcome. This is an exploratory finite-sample
study, not a novelty claim or a characterization of population optima.

## Common design

- Seeds/worlds 0, 1, 2; frozen source snapshot and SHA-256 manifests. Historical
  checkpoints are verified before use. Raw outputs/checkpoints/logs stay under
  ignored `Accessibility/results/next_campaign_v1/`.
- Identical examples, observation noise, label noise, initialization and minibatch
  indices across matched methods wherever applicable. Different stages have
  explicit purpose-specific random streams. Train, normalization, recovery fit,
  recovery selection, recovery diagnostic, head fit/validation/reference, downstream
  train/validation/test are separate. Recovery normalization uses regularized
  Cholesky whitening, consistent with the joint penalties' coordinate convention.
- Five-dimensional bottleneck is supplied. No factors, true functions, edge graph,
  or downstream targets enter encoder, recovery, head fitting, or marginal matching.
  Evaluation reads factors after freezing and hashing fitted states. Source/target
  split is by observed/absent **interaction edges**, not absent factor-value support.
- Heads: 8,192 unlabeled fit, 2,048 validation, 4,096 reference; 2,000 Adam steps,
  batch 256. Shared scalar network width16, independent bivariate networks width16,
  generic network width32. Each exposes10 features. Additive nuisance decoders
  have the same architecture. Selection uses observable validation loss only.
- Fixed tanh/spline/random banks have160 pair features each, Hermite90. Compact
  variants fit an unlabeled reduced-rank observation decoder and expose10 features.
  Fixed `tanh(2u)` products expose10 without fitting. The complete570 dictionary
  is a larger-capacity reference, not a matched-width method. Endpoint moments
  learn20 scalar coefficients in a prescribed tanh basis. Parameter counts and
  fit times are recorded separately from exposed width; budgets are not equal FLOPs.
- Readers use actual-reference covariance whitening, norm bound2, ridge chosen on
  downstream validation. Noisy budgets32/128/512 use five paired noise draws;
  16,384 unnoised labels estimate finite-sample approximation error. Test8,192.
  Primary128 means128 training **and**128 validation labels. The largest budget
  is not an exact population optimum. All source/unseen errors are reported.
- Primitive axis error uses evaluation-only permutation/sign matching. Affine
  factor extraction and a fixed256-tanh nonlinear probe are distinct diagnostics;
  neither estimates mutual information. Pair-product readouts, covariance rank,
  Gaussian characteristic-function discrepancy, and observable H3 spectra are saved.
- Average tasks/noise within each seed, then compute paired differences and Student
  t95% intervals across independent seeds/worlds. Three seeds have little inferential
  power. No task/noise pseudo-replication; no multiple-comparison significance claims.

## 1. Joint disentanglement

Reuse each historical 5,000-step logdet+SIGReg checkpoint. Fork it into A (no extra
penalty), D (local-Jacobian L1), E (guarded H3), each with2,000 matched additional
updates and fresh shared training pool. This tests **joint fine-tuning**, not
regularization from initialization. B/C apply DSReg/designated-anchor higher-order
recovery to the final A checkpoint. Also evaluate D/E before and after the matching
post-hoc rotation. Primary paired comparisons: D−B and E−C; aligned variants secondary.

D is explicitly a new differentiable extension of the pinned DSReg local-ridge
formula: gradients flow through codes, differences and the solve; nearest-neighbor
indices alone are detached. There is no alternating encoder/rotation loop. Batched
32 anchors and32 neighbors keep training feasible. Frozen B uses the pinned
optimizer (128 anchors/neighbors,150 steps,2 restarts). Different optimization
budgets and the historical dense renderer's violation of distinct DSReg footprints
limit interpretation; this is not a general DSReg failure test.

E uses the historical **designated cubic anchor**; applying pure-diagonal H3 to
all channels of the historical dense nonlinear renderer would be misspecified.
Cross-fitted quadratic residualization precedes the third-Hermite tensor. Let
T_(1) be its latent-mode unfolding, s its singular values, and f=.5 times the
initial frozen calibration spectrum. The penalty is

    off_diagonal_energy / (total_energy + 1e-12)
        + 2 max_i [max(0, f_i-s_i)/f_i]^2.

Reject nonpositive reference floors. A zero tensor or a lost unfolding rank costs
at least2, while any orthogonal orientation of the reference tensor costs at most1
and has zero barrier. Thus annihilating identifying moments cannot globally minimize
**this penalty**. It does not prove the full weighted SSL objective preserves
information, that finite-sample moments reflect population signal, or that observed
rank implies uniquely identified factors. Record independent held-out spectra and
barrier violations, not just the training ratio. No expansion of E if the held-out
floor fails. The raw moment loss's zero-tensor loophole is a retained negative control.
Joint weight.1 is fixed, not selected on downstream results. Old auxiliary interaction
channels still enter only the post-training head in this experiment; Experiment3
addresses that limitation. New-world joint variants remain gated on Experiment1 review.

## 2. Distortion mechanisms

Use the historical pilot's scalar functions and auxiliary observations, fresh paired
splits, and exact Gaussian factors as starting coordinates. Identity plus rotation,
smooth nonlinear mixing, monotone coordinatewise cubic transforms and Gaussian noise
at strengths.2/.5/1. Apply raw, DSReg and automatic higher-order recovery in every
controlled case. Recovery sees distorted codes and unlabeled auxiliary observations.
The exact distortion type/strength is never supplied to recovery.

Nonlinear mixing rotates coordinates2/3 by2*pi*s*Phi(z1). It is smooth, invertible
and preserves the joint Gaussian distribution; poor linear extraction here is not
information loss. Coordinatewise cubics are invertible and separated but non-Gaussian.
Noise has factor Bayes MSE s²/(1+s²). Orthogonal and invertible distortions have zero
information-theoretic loss. Plot both axis and affine extraction error, with unseen
interaction error, against strength. Include the actual frozen historical raw and
recovered representations without retraining their encoders.

At strongest nonlinear-mixing/coordinatewise/noise distortion only, evaluate scalar
network width64 and slope gains.5/2, with renormalized target variance and measured
scalar derivative energy. These are prespecified capacity/sensitivity diagnostics,
not a full factorial sweep; learned/neural and endpoint estimators remain separate.

## 3–4. Interactions in original observations and fixed-feature comparisons

For each world draw a hidden five-cycle. Let h_i(z)=(z+c_i z³)/sqrt(1+6c_i+15c_i²),
c_i in[.1,.3], and odd unit-variance scalar mixtures a_i. Form ten components:
five h_i and five cycle products a_i(z_i)a_j(z_j). A dense16-by10 orthonormal linear
mixing produces the observation, plus independent Gaussian noise. Two static views
share z and have independent observation noise; no temporal prediction or interventions.
No nonlinear rendering follows the mixing, so all five absent mixed partials vanish.

Noiseless injectivity follows from the mixing's left inverse and strictly increasing
h_i. There is no affine latent readout: global odd/even parity removes the pair
terms; canceling the nonzero independent cubic coefficients forces all univariate
coefficients to vanish. This does not assert nonlinear preprocessing is difficult.
The benchmark supplies independent Gaussian factors, known dimension, a monotone
additive core and identifiable cubic moments; all are explicit favorable assumptions.
Dense observation footprints do not meet DSReg's distinguishing-footprint condition.

World families cycle through tanh/erf/rational for seeds0/1/2. Family and seed are
confounded in this smoke run; draw several independent worlds per family before
making family-specific claims. An additional world per seed uses unrelated endpoint
functions for different observed edges; unseen functions there are not identified
from observations, so failure is expected. This is a separate fresh pretraining run.

Oracle-factor head checks run before fresh GPU encoder training. The dependency gate
requires successful completion, **not** a favorable downstream number. Poor oracle
performance is retained and blocks later confirmatory recommendations, not tuned away.
All fresh encoders use5,000 logdet+SIGReg(.1) updates. Compare raw, DSReg and automatic
higher-order representations. Fit PCA-all, Nyström RBF kernel PCA-all, and full-input
FastICA independently of labels; ICA chooses five components by marginal logcosh
contrast then marginal Gaussianization. Report convergence flags. Evaluate each
observation baseline both raw and with the same higher-order recovery. ICA uses all16
coordinates; no known-block slicing. These are strong specified baselines, not an
exhaustive proof against all observation-only algorithms.

Experiment4 reuses exactly these encoders, observations and fitted heads, including
independent pair networks and the generic head. Compare neural shared functions with
**each** compact fixed bank and the full dictionary; do not select the best fixed
method using test targets. A compact observation-prediction projection can omit
unseen directions; its failure is not evidence all fixed pairwise representations
must fail. The endpoint estimator itself learns within a fixed dictionary.

## 5. Predictability and accessibility

Fresh training from common initialization on matched paired-view samples. Conditions:
reference rho(.9,.7,.55,.4,.15), higher minimum rho(.9,.85,.8,.75,.7), interaction
strength.25/2, and pair-persistent views with rho=.9 plus an independent global
sign flip of view2. The latter preserves each Gaussian marginal, annihilates linear
factor correlations and preserves predictive odd-pair products. This is a controlled
synthetic paired-view mechanism, not a claim about natural augmentations.

Compare alignment, symmetric learned predictor (5→64→5, stopped target on each side)
and logdet, each with SIGReg weights.1/.3;5,000 matched updates. Extra predictor
parameters are reported. Select the triple minimizing worst pairwise validation
covariance-RMSE gap/.1 and whitened-CF discrepancy gap/.002, ties by covariance error.
No latent or downstream selection. Only report a marginal-matched comparison when
all three ranks are5 and both tolerances hold; otherwise label objective attribution
confounded. All candidates' marginal/predictive metrics remain in raw training logs.
No per-coordinate Gaussianization is passed off as joint Gaussianity. Whitened CF
on finite random slices is a diagnostic, not equality of marginal laws.

Reports show a common fixed256-tanh cross-view predictor fitted on unlabeled head-fit
pairs and evaluated on independent validation pairs, alongside normalized optimal
linear predictability, primitive/pair accessibility and shared-head
source/unseen risk for raw and higher-order codes. Better prediction and worse
accessibility support a finite-sample tradeoff only when paired uncertainty and
marginal diagnostics support both; they do not establish a population guarantee.

## Execution and decision rule

Future submissions use stage-specific wall times from `slurm_minutes` in the
configuration: oracle5, joint10, distortion30, reuse20, objectives35 and report5
minutes. These include a buffer over observed per-seed runtimes of roughly1,2,
10–14,9 and15 minutes respectively. Reassess them for changed workloads. The
original submitted campaign retains its frozen six-hour worker limits.

`submit_campaign.py` snapshots code, configs, dependencies, this protocol and local
setup checks; submits oracle, joint, distortion, reuse(after oracle) and objectives
arrays of3; then an after-any report job. No results are awaited in the submitting
conversation. Experiment4 has no independent encoder jobs. Failed cases are recorded
and preserved; reports describe missing/cancelled tasks rather than treating them
as successful. CPU two-update checks test plumbing only and are not research results.

After smoke, recommend a larger prespecified comparison only if its controls pass,
all three seeds finish, its oracle condition is adequate, and the observed improvement
has a consistent direction without an obvious information/width/normalization shortcut.
A wide or mixed-sign interval means inconclusive; expected negative controls remain
valuable. Approximately20-seed expansion requires subsequent review and is never
launched automatically by this code.
