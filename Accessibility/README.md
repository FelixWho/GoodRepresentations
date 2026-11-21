# JEPA objectives, factor axes, and interaction accessibility

The goal is a precise contribution to **what makes a learned representation
good**: do JEPA objectives retain factors in a form that makes their interactions
cheap to read out? This experiment separates three claims:

- **A:** objective choice changes low-degree accessibility at comparable marginal quality.
- **B:** recovering axes reduces the labels needed by sparse interaction readouts.
- **C:** higher-order observation statistics identify axes under explicit assumptions.

Neither factor recovery nor a successful product probe establishes compositional
computation. Population-optimum guarantees do not automatically apply to these
finite neural-network runs. The [handoff](resources/handoff.md) defines the task;
the [research note](resources/objectives_axes_interactions.pdf) supplies context.

**Completed pilot:** [conclusions and measured results](REPORT.md). The Slurm run
contains 108 trained encoders with complete frozen recovery and probe evaluations.

## Run on Slurm

From the repository root:

```bash
# Optional independent environment; the cluster launcher accepts PYTHON overrides.
python3 -m venv .venv-accessibility
.venv-accessibility/bin/pip install -r Accessibility/requirements.txt
export PYTHON="$PWD/.venv-accessibility/bin/python"

# Reproduce supplied scripts unmodified before learned experiments.
"$PYTHON" Accessibility/scripts/reproduce_prior.py
bash Accessibility/slurm/submit.sh
```

[run.slurm](slurm/run.slurm) requests account `compute2-myu`, partition
`general-gpu`, one GPU, eight CPUs, 64 GB and four hours. Its cluster default
Python is `/home/wg-fhu/WeatherEngression/.venv/bin/python`; `PYTHON`, `CONFIG`,
`REPO_ROOT` and `OUTPUT` can override defaults. CUDA is required and checked;
there is no silent CPU fallback. Training uses the GPU; moment estimation and
small matrix probes use CPUs in the same allocation. Each job gets a new output
directory, source snapshot, checkpoint hashes and Slurm log. Do not reuse an
output directory with changed code or configuration.

The first submitted GPU pilot is job **4647432**, with output
`results/slurm_4647432/`. Its independent CPU smoke/evaluator check is job
**4647454**. The earlier `results/learned_jepa/` is explicitly the **CPU pilot**.
`results/smoke/` and job-local smoke directories are execution checks only.

To run the analytic evaluator checks and frozen-code smoke test for another job:

```bash
sbatch --export=ALL,OUTPUT=Accessibility/results/slurm_JOBID Accessibility/slurm/check.slurm
```

After training, recovery, probes and controls complete, generate tables and plots:

```bash
"$PYTHON" Accessibility/scripts/report.py --input Accessibility/results/slurm_JOBID
```

The individual entry points are `train_encoders.py`, `recover_axes.py`,
`evaluate_probes.py`, `run_controls.py` and `analytic_controls.py`. Each accepts
`--help`. For local checks:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -m unittest discover -s Accessibility/tests -v
```

## What is implemented

[gpu_pilot.json](configs/gpu_pilot.json) fixes three seeds, linear and three-hidden-layer
tanh encoders (width 64), 2,000 AdamW updates, batch 256 and 16 SIGReg slices.
Six worlds cover d=2/d=8, anisotropic/isotropic/high correlations, Gaussian inputs
and injective `(AZ, t(Z))` inputs. Each method shares initialization, minibatches,
normalization data and optimizer budget. Encoders use known synthetic dimension
`d`; this experiment does not estimate primitive cardinality.

For `Z_v = sqrt(rho) S + sqrt(1-rho) E_v`, targets are the **view-specific `Z_v`**.
Shared `S` has separate error measurements and irreducible single-view uncertainty.
No latent labels enter encoder training or recovery. Evaluation labels are used
only after freezing. All sampling splits have deterministic, distinct names.

The minimized task terms are `MSE/4` (alignment), `-||C||_F²/(2d)` (optimal
linear prediction), and `logdet(I-CCᵀ)/(4d)` (logdet). Each combines
`(1-lambda) task + lambda SIGReg`, with `lambda=0.1`. SIGReg follows the existing
MINIMAL quadrature and batch scaling; the compatibility test checks it directly.
Training estimates centered cross-covariance after per-view whitening with a
`1e-5` covariance ridge. Held-out scores use empirical whitening, with a `1e-8`
eigenvalue floor guarding degenerate covariances; raw eigenvalues are recorded.
Cross-covariance singular values are never clipped. These finite-batch losses are estimators,
not exact population constraints. Final checkpoints are fixed in advance.

Recovery uses separate normalization, fitting, unlabeled selection and diagnostic
samples. Degree-two control variates are cross-fitted inside the fitting split.
All coordinate Hermite-3 contractions are jointly diagonalized with three
initializations; selection uses unlabeled validation residuals. Single/raw/joint/
residualized variants, no recovery and DSReg are included. DSReg uses the pinned
upstream optimizer through the repository's local-ridge Jacobian adapter; its
128-anchor approximation and limited optimization budget are disclosed in results.
The oracle rotation and signed-permutation naming use evaluation-only calibration
labels, never downstream feature selection. Their reconstruction test set is separate.

Downstream labels use fresh factors, identical task pairs, examples and noise
across all methods. Each budget `n` consumes **n training plus n independent
validation labels**. Excess risk is test MSE against the noiseless conditional
mean. Unknown-pair probes include one-term and up-to-three-term selection,
two-coordinate quadratic ridge, complete degree-two ridge, and a spectral
rank-two bilinear approximation. The last is explicitly not a globally optimized
rank-constrained fit. Dense ridge uses an orthonormal Hermite basis and isotropic
penalty, with a numerical rotation-invariance test.

Known-first-factor controls use the restricted dictionary `G * V_k`: 100 paired
repetitions at d=64. Its dense/rank-two learner is `G` times a dense linear
combination, and its coordinate-limited learner can access `G` plus at most two
coordinates of `V`. Unknown-pair d=64 controls use the full quadratic dictionary
and 12 repetitions. They are different statistical tasks. Learned-code probes
use five tasks per encoder seed; uncertainty averages those tasks **within seed**
before computing Student-t intervals over the three independent encoder seeds.
New readouts include fitted intercepts and use a fixed ridge grid
`[0.001, 0.01, 0.1, 1, 10]` with independent validation. The original archive used
different seeds, no intercept and cross-validation; its numbers are reproduced
in their original setting rather than substituted into these new experiments.

Constructed recovery controls use 12 repetitions, d=8 and 10,000 fitting samples,
with cubic, nonpolynomial, absent, repeated, quartic-contaminated and weak anchors.
A three-random-contraction ablation checks reduced contraction count. Equal cubic
amplitudes alone do not invalidate joint identification; a separate exact example
shows a repeated single-contraction profile. Mixed quartic structure is invisible
to the population cubic diagnostic, not absent from the observation. Original
median-of-means/heavy-tail checks remain a separate reproduced ablation.

## Evidence and limitations

- `reproduction/archive/`: exact ZIP contents, never edited.
- `reproduction/rerun/`: byte-identical scripts and regenerated outputs.
- [comparison.json](reproduction/comparison.json): eight successful numerical
  executions. Numerical fields match at `atol=1e-8, rtol=1e-6`; one NumPy-version
  metadata difference remains explicitly recorded. The PDF builder was not run
  because ReportLab is absent; the supplied PDFs are preserved.
- `results/slurm_JOBID/{learned_jepa,axis_recovery,probes,controls}/`: new experiments.
- `results/slurm_JOBID/report/`: CSV/JSON tables, audit and scientific figures.

The primary quality gates and pairwise tolerances are fixed in the config.
Reports retain every seed, display failed gates and avoid calling unmatched
differences an objective effect. Three seeds and 2,000 updates are a pilot, not
a convergence or global-optimality certificate. Flexible probes are finite MLPs,
so failure does not prove information loss. The orthogonal-code premise can fail
for learned encoders; its error is reported rather than assumed away. The
benchmark supplies an observable anchor and known dimension. There is no
held-out-combination shift or natural-image experiment in this pilot.

All generated experiment outputs remain local and are ignored by Git, including
JSON/CSV results, figures, checkpoints, fitted rotations, reproduction reruns and
the generated comparison report. The results guide, concise conclusions, code,
configs and supplied reference archive remain versioned. Detailed result links
in these documents refer to local artifacts; regenerate them with the saved
commands. The reproduction runner creates its working copy from the archive.
