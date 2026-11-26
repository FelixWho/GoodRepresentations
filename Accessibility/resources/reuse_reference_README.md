# Reusable interactions: research update, 22 November 2026

Start with `output/pdf/jepa_reusable_interactions_research_update.pdf`.

## Main question

Can nonlinear scalar functions learned from observed interactions be recombined
so that different interactions become accessible to a small linear reader?

The conditional theorem connects population observation-prediction loss to
linear accessibility on an absent interaction. It requires independent frozen
coordinates, shared scalar function spaces, and sufficient local observation
rank. Its architecture is a constrained observation-prediction extension of
JEPA. It is not a decoder-free method or a new proof of factor recovery.

## What was executed

1. Exact finite-grid and algebra checks (theory/check_theory.py), plus the
   odd-function recovery-compatibility quadrature (theory/check_recovery_compatibility.py).
2. Exact normalization/allocation controls (method/verify_controls.py).
3. A 12-seed finite-data scalar-space fitting pilot on oracle coordinates
   (reuse_pilot/check_reuse.py): 16,384 unlabeled samples, 5 factors, 12 observed
   coordinates, 8 known candidate scalar modes per factor, one learned mode
   per factor. Only 5 of 10 pair interactions occur in observations. The learner
   receives neither the observation graph nor true function coefficients.

The pilot obtains mean population absent-pair MSE 0.001465, compared with
0.981840 for fixed random endpoint functions and 0.988176 when observation
interaction signal is removed. Unrelated function tasks have error about 1.
A complete fixed 640-feature dictionary has population error 0. The learned
head exposes 10 products but uses the full candidate bank during fitting.
These are compression/reuse results under a specified model, not a comparison
of matched training cost. Heads are saved before evaluator targets are read.

No encoder training, neural-head training, finite-label probing, or held-out
state-support experiment was run. No Slurm jobs were launched. The original
20-seed learned JEPA experiment remains a separate, previously completed study.

## Reproduce

From the extracted package root, with Python 3, NumPy, and SciPy:

```bash
OPENBLAS_NUM_THREADS=1 python analysis/research_push_20261122/theory/check_theory.py
OPENBLAS_NUM_THREADS=1 python analysis/research_push_20261122/theory/check_recovery_compatibility.py
OPENBLAS_NUM_THREADS=1 python analysis/research_push_20261122/method/verify_controls.py
OPENBLAS_NUM_THREADS=1 python analysis/research_push_20261122/reuse_pilot/check_reuse.py
```

Tested here with NumPy 2.3.5 and SciPy 1.17.0. Numerical results and saved heads
are included. Re-running writes each result beside its script. NPZ archive byte
hashes can differ if archive metadata differs, even for identical arrays; use
array and result comparisons to assess numerical reproduction.

To regenerate the PDF, install reportlab, matplotlib, and DejaVu fonts, then run
`python analysis/build_reuse_research_note.py` from this root. The report helper
is included. PDF page images are QA intermediates and are not included.

## Read next

- theory/reuse_loss_theorem.md: formal theorem, proof, sharpness, rank extension,
  and model-misspecification bound.
- theory/findings.md: identifiability, reuse, and paired-view distinctions.
- theory/recovery_compatibility.md: odd nonlinear pair effects leave third-Hermite
  orientation moments unchanged under the existing recovery premises. The general
  sine/cosine oracle pilot is broader and is not covered by this restriction.
- method/findings.md: scale/span/allocation diagnosis on existing checkpoints.
- prior/findings.md: known methods and qualified novelty boundaries.
- prior/reuse_pilot_audit.md: independent code and evidence audit.

Paths above are relative to `analysis/research_push_20261122`.

## Incremental next work

First diagnose the old result by actual-whitening saved heads, then refitting
with actual covariance, then balancing pair capacity. All comparisons need the
same reader geometry. Next, run the new absent-interaction test with learned
factor coordinates, strong fixed dictionaries, and a specified adaptive
observation-prediction baseline. Include finite-label curves and local-rank,
no-signal, unrelated-function, and imperfect-axis controls. No claim of broad
compositionality or exhaustive novelty follows from the current checks.
