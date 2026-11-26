# Reliability and recovery assumptions — fixed protocol

This follow-up validates the existing third-order recovery rather than proposes
an interaction regularizer. Configuration: `configs/validation.json`. Seeds
100–119 are fresh; the old three-seed results are not pooled into inference.
One renderer is fixed: uncertainty concerns independent samples and optimizer
seeds conditional on that world, not variation across renderers. No labels enter
encoder fitting, recovery, anchor selection, or their hyperparameters. Supervised
readouts alone use their separate training and validation labels.

## A: reliability, and D: frozen downstream tasks

Use the unchanged d=4 two-layer nonlinear world and existing finite-pool protocol:
16,384 paired examples, 5,000 updates, batch 256, tanh width 64, AdamW 0.001,
weight decay 0.0001. Paired and shuffled JEPA use unchanged logdet+SIGReg, lambda
0.1, identical initialization and minibatches. ICA uses the known warped block,
three unlabeled-contrast-selected restarts and marginal Gaussianization. This
supplied block boundary remains an advantage for that baseline.

Deep CCA uses two separately parameterized encoders, each the same architecture
as JEPA, negative mean singular values of the regularized whitened cross covariance,
sample normalization n−1 and covariance ridge 1e-5. Both encoders receive 5,000
updates on the same paired batches. View-0 encoder initialization matches JEPA;
view-1 initialization is independent. The second network doubles training
parameters; inference uses view 0 alone. No SIGReg is added. This is a finite-budget
implementation of the correlation objective, not a reproduction of the original
paper's optimizer or a claim that it is fully tuned. Reference:
https://proceedings.mlr.press/v28/andrew13.html (Andrew et al., 2013).

Recovery uses unchanged fit/select/diagnostic splits of 10,000/4,096/4,096,
with separate normalization 4,096, then separate evaluation calibration/test.
DSReg optimization is concentrated in C, not repeated across A's learned models.
All raw/residual single/joint variants, no recovery and evaluation-only oracle
rotation remain in A. Report orthogonal-premise MSE, covariance/Gaussianity,
training histories and held-out CCA loss; no convergence theorem is claimed.

Freeze every model and rotation before opening evaluation labels. Five matched
unknown-pair tasks per seed use unit Gaussian label noise and budgets
16,32,48,96,192,384, each with n additional independent validation labels and
2,048 fresh noiseless-target test examples. The inherited task includes a random
sign multiplying the pair product, shared across methods. Readouts: one-term,
up-to-three-term OMP, dense quadratic ridge, spectral rank-two bilinear control,
and the existing two-coordinate control. The bilinear fitter is spectral ridge
truncation, not a globally solved constrained problem. Complete Hermite degree-2
ridge with isotropic penalty must be invariant under orthogonal recovery.

Primary comparisons: paired JEPA+residual-joint versus ICA+same recovery;
JEPA recovered versus unrecovered; JEPA versus shuffled; JEPA versus Deep CCA.
Primary endpoint: one-term excess MSE at 48+48 labels. Pair-product reconstruction
is secondary. Average tasks within each seed, then use paired Student-t 95%
intervals across 20 seeds; report win counts and Bonferroni 98.75% intervals for
these four primary comparisons as a family. Other intervals are pointwise.
No seed dropping, test selection, optional stopping, or adaptive retuning.

## B: unknown anchors and anchor removed

Compare (i) the engineered coordinate available but unidentified to selection,
and (ii) that coordinate absent from pretraining, recovery and prediction.
Condition (ii) trains a fresh matched JEPA encoder with four input coordinates.
The remaining block is exactly the same invertible composition of rotations and
strictly increasing cubics as A: f'(u)>0, hence each layer has a unique inverse.
No factor information is destroyed in the noiseless observation map. This is
information preservation, not a proof of blind factor identification from any
chosen statistics or of recovery by this encoder. The inverse and renderer
matrices are never supplied to fitting. An analytic inverse test verifies it.

Candidate anchors: every standardized observed coordinate plus 32 seeded random
unit projections. Observation scales/means use the existing separate normalization
split. The same cross-fitted degree-2 residualization and third-order estimator
are used for each candidate. Candidate rotations use three existing Jacobi starts;
unlabeled selection uses held-out diagonal signal reproducibility penalized by
held-out off-diagonal energy, normalized by training residual variance. Final
third-split diagnostics are never used for selection. One fixed random projection
and the designated coordinate (available condition only) are controls; the latent
oracle rotation is evaluation-only. No label-derived choice or acceptance gate.
Selection is allowed to return a poor anchor; that is retained as failure.

Use all 20 seeds. Fixed recovery-observation stress grid: amplitudes 1, 0.25, 0
and independent additive Gaussian noise SD 0, 0.2, in normalization-split units.
This perturbation is applied to the observations offered to anchor recovery;
encoders and their clean prediction inputs remain frozen. Thus it isolates
anchor-estimation signal/noise, not end-to-end noisy-input robustness. Noise is
paired across amplitudes/methods; zero amplitude is an intentional negative
control. Positive-amplitude noiseless cases should be scale invariant. All
methods share the same normalization/fit/select/diagnostic sample pool. Report
axis/pair-product errors throughout; downstream curves use the clean amplitude-1,
noise-0 condition only. No result-driven expansion of the grid.

## C: complementary structural regimes

Use supplied exact population-normalized codes U=ZQ, d=4, standard Gaussian Z,
with a fixed seeded orthogonal Q per replicate, no encoder. Observations are
X=A f(Z), A with sparse/private or dense/identical dependency footprints and
A^T A=I, as in the earlier controls. There is no extra designated anchor.

Signal present: f(z)=[z+0.1 H3(z)]/sqrt(1+0.1²·6).
Signal absent: f(z)=[z+0.02 H5(z)]/sqrt(1+0.02²·120), with
H3=z³−3z and H5=z⁵−10z³+15z.
The derivatives before scaling are at least 0.7 and 0.4, respectively (H4 has
minimum −6). Both maps are globally invertible and nonlinear. The active
coordinate derivative functions cannot cancel identically across independent
variables. Sparse footprints distinguish factors; dense footprints coincide.
Both maps have unit marginal factor variance before A.

Hermite orthogonality makes E[(a^T X) H3(U)] exactly zero for every a in the
absent condition, including mixed tensor entries and every orthogonal Q.
Lower-degree residualization cannot introduce a population H3 component.
This is verified by exact polynomial Gaussian quadrature, not just a noisy Monte
Carlo check. H5 remains informative: zero third-order signal is not absence of
all higher-order information or an information-theoretic impossibility claim.

Compare no recovery, raw joint and residual joint for a fixed random projection,
automatic selected-anchor recovery, DSReg 150×2 and 1,000×8, and evaluation-only
oracle rotation. All candidate projections see the full observations. Run 20
paired seeds at 10,000 and 50,000 recovery-fit samples with fixed selection and
diagnostic pools of 4,096, normalization 4,096 shared by all methods. Larger n
is a prespecified estimation diagnostic; never choose a better n per seed.
DSReg uses its pinned official local-ridge Jacobian and L1 optimizer, 128 anchors,
128 neighbors, ridge 0.001. Record pre/post loss, held-out sparsity, optimizer
budget, timing, and orthogonality. Finite-budget loss differences are optimization
diagnostics, not convergence certificates. Analytical Jacobians and true-axis
sparsity are post-freeze diagnostics only, never supplied to recovery.

Neither dense footprints nor zero H3 alone proves that *all algorithms* fail.
Report actual successes and failures; do not tune away expected null-condition
failure or claim universal superiority.

## Records and limits

Slurm jobs save raw per-seed JSON, fit states/checkpoints, all selected rotations,
configs, source snapshots, logs and hashes under gitignored results/. Source and
concise reports stay versionable. Tests cover CCA against independent symmetric
whitening and gradients, absent-signal population moments, invertibility, anchor
selection's split discipline and dense invariance. Report every incomplete run
explicitly. All downstream evaluation is IID; no unseen-combination or reusable
computation claim follows. Fixed renderer, known dimension, finite optimization,
long tails and linear anchor candidate class remain limitations.

## Pre-analysis correction: require full-axis separation

An implementation audit found that the initial anchor-selection score used total
reproducible diagonal energy. A rank-one tensor can have arbitrarily large energy
while leaving a rotation among three other factors unidentified. Before aggregating
the campaign results, replace that score with

min(i<j) <d_train,i − d_train,j, d_validation,i − d_validation,j>
minus validation off-diagonal energy, divided by training residual variance.

Here d_i is the vector of diagonal entries for axis i across all contraction
matrices. In the exact orthogonal tensor model, pair separation equals
lambda_i²+lambda_j². Thus all pairs have positive separation when at least d−1
components carry signal; a rank-one tensor in d=4 correctly fails this check.
This change uses no factor labels. Negative/no-signal scores are retained; there
is no outcome-based fallback or tuning to rescue the null condition. All other
candidate counts, splits, algorithms, budgets and noise settings stay fixed.

The earlier B/C runs are preserved as `superseded_energy_score/`, excluded from
the final tables and superseded in full. A's encoder training and original
recovery comparison are unchanged. The revised score has an analytic degeneracy
regression test and fresh smoke check before the full B/C rerun. This is a
recorded protocol amendment prompted by a mathematical implementation audit,
not an undisclosed prespecified original score.
