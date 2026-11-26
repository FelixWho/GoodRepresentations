# Frozen JEPA interaction-head protocol

This protocol implements [the supplied handoff](../../resources/interaction_handoff.md).
It is fixed before the smoke test. The hypothesis is that unlabeled paired
statistics improve prediction without sacrificing access to individual products.
This is an IID accessibility study, not a new recovery or encoder-training study.

## Fixed base and splits

Reuse all paired-JEPA checkpoints from validation campaign 4653057, seeds
100–119, and their saved `residual_joint` axes. Both files must match the
previous campaign's recorded hashes. No oracle alignment, coordinate selection,
checkpoint selection, recovery refitting or encoder update is allowed. All four
coordinates are retained, including their original signs and ordering. The
previous recovery used a designated observed anchor; that supplied structure is
inherited by this study. Recovered axes are approximate, not exact factors.

Use the same nonlinear renderer and paired Gaussian latent channel as before.
Fresh split names start with `interactions_v1_`: 16,384 fitting pairs, 8,192
selection pairs, 32,768 test pairs and 16,384 diagnostic pairs. These are separate
from pretraining and recovery data. Every method receives identical samples.
Fit product means/scales and primitive means/scales on pooled fitting marginals
only. Products are formed from the saved recovered coordinates **before** this
new centering/scaling. Do not whiten the six-product dictionary: its coordinates
remain the original six tasks. Separately whiten each head using the pooled
fitting covariance. Retain the standardized primitive base alongside it.

## Heads, prediction and coverage

The eight requested methods are base only, full expansion (six extra dimensions),
top-three products, random products, random rank-three projection, random balanced
grouping, sorted balanced grouping, and full-covariance grouping. All competitors
except the two references have exactly three extra dimensions. Balanced heads
sum pairs of standardized products with coefficients `1/sqrt(2)` before head
whitening. Enumerate all 15 partitions. Random choices are fixed by seed.

Estimate each product's signed cross-view correlation on fitting data. Top-three
selects by squared correlation; sorting groups adjacent signed correlations.
Full-covariance selection maximizes **selection-set** explained variance of a
head-to-head predictor fitted on fitting data, with both view directions pooled.
Every candidate gets identical normalization, training and selection budgets.
This uses all cross-covariance entries through least squares; it does not apply
the orthonormal formula to dependent coordinates. Regression includes an
intercept and uses covariance pseudoinverses with relative cutoff `1e-10`.

Primary prediction: dense affine **H(view 1) → H(view 2)**, symmetrized over
directions. Report per-dimension MSE and `1 - SSE/SST`, where SST uses the fitting
target mean. For orthonormal population heads the explained score is
`||A K A^T||_F^2 / m`. Also report **[U,H](view 1) → H(view 2)** and the common-target
**[U,H](view 1) → all six standardized products(view 2)**. The last metric includes
base only. Base only has no head-to-head score; full expansion has a different
target width and is a capacity reference. These target differences must remain
visible in the results table.

Accessibility: fit a separate dense affine readout from `[U,H]` to each of the six
same-view standardized products on fitting marginals. Evaluate both held-out
view marginals; report all six MSEs, their mean, maximum and 90th percentile.
Also save raw-product MSEs in original units. Finite-sample readouts estimate the
best linear error; they are not population infima. Equal coefficients alone do
not guarantee equal accessibility on dependent learned products.

A ninth, prespecified diagnostic method, **coverage-constrained full covariance**,
selects the highest-scoring partition whose selection MSE for **each** product is
at most the sorted partition's corresponding error plus 0.02. The sorted
partition is always feasible. This uses only unlabeled products, not true
factors. It may select the sorted partition. The tolerance means two percentage
points of fitting-standardized product variance; it is not exact equality.
Save and evaluate every partition for prediction-versus-coverage plots. Do not
select a method using its test-set frontier.

## Off-diagonal signal and controls

Run the attached reproduction bundle's six unchanged CPU checks on Slurm. Record
its diagonal-case checks and 20-seed mixture study separately from new learned
results. The available Python 3.9 research environment uses NumPy 2.0.2 / SciPy
1.13.1, rather than the bundle's Python-newer pins (2.3.5 / 1.17.0); this runtime
deviation must be disclosed, not hidden by modifying the supplied requirements.

Our mandatory exact Gaussian control uses Gaussian quadrature for all moments
through degree four. Every rank-three head must give mean accessibility MSE 0.5,
every balanced head must give all six errors 0.5, and full expansion must give
zero. Test general-covariance regression against direct least squares and the
whitened covariance formula.

Estimate symmetric standardized-product cross-covariance separately on selection
and diagnostic pairs, using fitting scales. The sum of products of corresponding
off-diagonal estimates is a noise-corrected signal-energy estimator; retain
negative estimates. Half the squared difference estimates the noise contribution
to their average squared norm. Report both, total energy and the signal/total
ratio, with across-seed uncertainty. These two data sets are independent
conditional on the frozen representation and fitting scales. Do not use the
diagnostic split to select a head. Three-seed smoke checks must report whether
off-diagonal signal exceeds estimation noise before the full run.

## Evaluation-only true factors and inference

After saving and hashing all fitted heads, generate six true latent pair targets.
Use the same train, validation and test examples across methods. Label budgets
16, 32, 64, 128, 512 have an additional equally sized validation set; use nested
prefixes within seed. Five common noise repetitions have variance 0.1. Test on
8,192 noiseless target examples. Compare dense affine ridge (validation selects
from penalties 0, .001, .01, .1, 1, 10 independently per task) and one-coordinate
affine readouts (validation selects the coordinate). The latter refers to the
stored separately whitened head coordinates; this class is basis dependent.
No labels influence the frozen heads. Average tasks and repetitions within seed.

Use paired Student-t 95% intervals over the 20 independent encoder/data seeds.
Primary comparisons are full covariance minus sorted and random grouping;
also report Bonferroni 97.5% prediction intervals for those two comparisons.
For the prespecified coverage-constrained comparison against sorted, report
paired differences and simultaneous one-sided 95% upper bounds over six product
errors (Bonferroni). A positive result requires a positive paired prediction
interval and coverage bounds within 0.02; absence of significant harm alone is
not evidence of equivalent coverage. Report the same coverage diagnostic for
the unconstrained comparisons, with no tuning or seed exclusion.

Report head fitting and total CPU time, rank/conditioning, and all raw per-seed
results. Building compressed heads still constructs six products. Use Slurm CPU
tasks because these frozen inference and small matrix calculations do not need
GPU training. Raw JSON/CSV/plots/checkpoints remain under ignored `results/`;
portable audit archives belong under ignored `exports/`.
