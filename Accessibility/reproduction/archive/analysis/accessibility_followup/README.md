# Objectives, axes, and learnable interactions

Working research package, 21 November 2026, Guarantees of ML.

## Read first

The accompanying PDF is the consolidated report. Its first page summarizes
the research decision; subsequent pages provide proofs, assumptions, actual
experimental results, and prior-work boundaries. This package contains the
complete derivation notes and reproducible code behind it.

These are controlled Gaussian-model results. No JEPA encoder was trained in
this investigation. Objective comparisons evaluate an analytically specified
Gaussian-preserving flow. Readout experiments fit actual finite-sample
predictors. Axis-recovery experiments estimate a rotation from constructed
features and an observed anchor, without factor labels in fitting or tuning.

## Directory guide

- `analysis/alignment_global_boundary/`: log-determinant global-optimum theorem,
  exact-Gaussian objective comparison, accessibility lower bound, and checks.
- `analysis/interaction_label_efficiency/`: finite label-complexity bounds,
  fitted sparse versus dense predictors, and exact rotation controls.
- `analysis/robust_moment_recovery/`: cross-fitted quadratic residualization,
  joint diagonalization, perturbation bounds, and a robust-moment ablation.
- `analysis/interaction_diagnostics/`: order-specific interaction-energy
  bounds, independent-block diagnostic, and quartic blind spot.
- `analysis/structural_mode_selection/`, `analysis/sparse_interaction_access/`,
  and `analysis/higher_order_interactions/`: original derivations and checks
  that the follow-up builds on.
- `analysis/build_accessibility_followup.py` and
  `analysis/three_directions_report_helpers.py`: report/figure generation.
- `output/pdf/jepa_objectives_axes_and_interactions.pdf`: complete report.

## Reproduction

Run commands from the extracted package root. Python 3.12, NumPy, SciPy,
Matplotlib, and ReportLab are sufficient for the calculations and report.
The optional threadpoolctl package avoids small-matrix BLAS oversubscription.
The PDF builder uses the system DejaVu TrueType font files under
`/usr/share/fonts/truetype/dejavu`.

```bash
python analysis/alignment_global_boundary/verify_objective_comparison.py
python analysis/interaction_label_efficiency/finite_sample_check.py
OPENBLAS_NUM_THREADS=1 python analysis/robust_moment_recovery/compare_estimators.py
OPENBLAS_NUM_THREADS=1 python analysis/robust_moment_recovery/robust_stress_test.py
OPENBLAS_NUM_THREADS=1 python analysis/interaction_diagnostics/check_diagnostics.py
python analysis/build_accessibility_followup.py
```

The saved JSON results are included, so generating the report does not require
rerunning every experiment. Each script records its own seeds and settings.
Monte Carlo intervals concern variation over simulated repetitions, not
uncertainty for a particular trained encoder. Errors in the supervised
readout experiment exclude its unit-variance irreducible label noise.

## Interpretation rules

- Exact marginal Gaussianity is a substantive assumption. Whitening alone
  does not give the log-determinant identifiability theorem.
- The main finite-constant label theorem grants both learners the first
  interacting factor. An unknown pair uses the separate full-dictionary
  extension, with its own bound.
- The recovery theorem assumes a faithful orthogonal code and an observation
  anchor with identifiable univariate Hermite components.
- The numerical joint diagonalizer is not claimed to find a global minimum;
  the deterministic guarantee also has a version using its attained residual.
- Robust median-of-means is not unbiased. The unbiased held-out diagnostic
  uses independent sample-mean moments and independent preprocessing.
- Dense rotation-equivariant predictors should not improve merely because
  coordinates are rotated. The sparse benefits and dense controls are both
  essential parts of the proposed mechanism.
- Generalization to unseen factor combinations is a separate empirical claim.
- The mathematical tools and several objective ingredients are established.
  The reports state the closest prior work and do not certify novelty.
