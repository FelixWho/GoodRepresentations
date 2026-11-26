# Nonlinear-world pilot: does paired-view training add value?

This protocol is fixed before running the experiment. One world, three seeds,
12 neural fits and six observation-only transforms per seed form a bounded
pilot, not a hyperparameter search. The primary hypothesis is that genuine
paired-view JEPA followed by the fixed higher-order recovery produces lower
pair-product reconstruction error and one-term downstream risk than unpaired
observation learning and the same JEPA loss with correspondence destroyed.

## Observations and removal of the affine shortcut

Let `Z_v = sqrt(rho) S + sqrt(1-rho) E_v` with independent standard Gaussian
variables and `rho=(0.9,0.7,0.4,0.15)`. For fixed dense orthogonal matrices
`A,B,C`, set

```
f(u) = (u + 0.2 u³) / sqrt(1 + 6(0.2) + 15(0.2)²)
X = ( f(f(ZA)B)C, t(Z) ).
```

The scalar `t` is the original cubic anchor with quadratic interactions. All
methods observe all coordinates; block PCA and ICA additionally receive the
boundary separating the warped block from the scalar anchor. Known dimension
four and the designated anchor remain supplied structure. No latent labels,
renderer matrices or inverse renderer enter any fit or model selection.

The warped block is invertible because each scalar cubic is strictly increasing
and each mixing matrix is invertible. More strongly, **no nonzero linear
combination of the observations is affine in Z**. The block's degree-nine
homogeneous part is, up to nonzero scales,
`[(ZA)^3 B]^3 C`. If a linear combination of its coordinates vanished
identically, invertibility of `A,B,C` and surjectivity of coordinatewise cubing
would imply a zero linear combination of the independent coordinate monomials
`u_i³`; hence all block coefficients must vanish. The anchor has degree three
and cannot cancel degree nine. Its nonzero cubic part then forces its own
coefficient to vanish. This excludes selecting an exposed linear block and
excludes an exact affine inverse. It does not exclude strong nonlinear
observation-only recovery or guarantee a JEPA advantage.

## Fixed comparisons

- JEPA: existing logdet plus SIGReg objective, three-hidden-layer tanh encoder,
  width 64, 5,000 updates, batch 256, lambda 0.1.
- Shuffled JEPA: identical initialization, batches, projection directions and
  loss, but a nonzero cyclic shift breaks view correspondence within each batch.
  Each view's marginal batch is unchanged.
- Autoencoder and Gaussian-regularized autoencoder: the same encoder and a
  width-64 decoder reconstruct standardized observations; the latter adds the
  same SIGReg term and lambda. They have extra decoder parameters, recorded
  explicitly. No pairing enters their losses.
- PCA on all standardized observations and PCA on the warped block.
- Symmetric tanh FastICA on the warped block, followed by empirical marginal
  Gaussianization. Three restarts are selected using unlabeled log-cosh contrast;
  convergence failures are retained.
- Nyström RBF kernel PCA on all standardized observations, 256 landmarks, with
  three fixed inverse bandwidths: 0.25, 1 and 4 times inverse median squared
  distance. Every bandwidth is reported; evaluation labels do not select one.

All methods see the same fixed pool of 16,384 pairs per seed. Observation-only
fits use both marginal views, without correspondence. Neural fits share update
counts and encoder capacity; total compute and decoder capacity differ and are
reported. Final updates are fixed in advance. This tests paired-view training
against these baselines; it cannot establish uniqueness versus every other
multiview method, convergence, or guarantees at a population optimum.

## Frozen evaluation and interpretation

Use the existing disjoint normalization/recovery/selection/diagnostic/calibration/
test splits and budgets. Compare no recovery, higher-order variants, DSReg at
150×2 and 1,000×8, and evaluation-only oracle rotation. Both recovery approaches
are tools with distinct assumptions. The primary recovery is residual joint
moments, fixed before results. Dense ridge invariance remains an evaluator check.

Primary downstream readout: one-term interaction selection at 48 training plus
48 independent validation labels. Also retain all original label budgets and
readout classes. Pair examples, tasks and noise across every representation.
Average five tasks within seed before pointwise Student-t intervals over the
three seeds. Report every seed, quality diagnostics and optimization history.

A lower reconstruction error after JEPA alone is insufficient: check the
strongest observation-only comparisons, shuffled pairing and downstream risk.
An empirical benefit here would remain conditional on this renderer, supplied
anchor/dimension, finite budgets and tested function classes. Failure may be
optimization or model mismatch; neither outcome proves an objective theorem.
No claim of novel identifiability, universal recovery or compositional
computation is made. Objective/covariance confounding from the previous pilot
is not resolved by changing the observation world.

Run with `sbatch Accessibility/slurm/nonlinear.slurm`. Configuration:
[nonlinear_pilot.json](../../configs/nonlinear_pilot.json).
