# JEPA objectives, factor axes, and interaction accessibility

Historical launch and design notes. For current results use the [campaign index](README.md).
Submission-time descriptions below are preserved as history.

The [reusable-interaction confirmation](protocols/REUSE_CONFIRMATION_PROTOCOL.md) starts with
three implementation-check worlds and then runs 24 fresh worlds with matched
negative controls. It compares shared functions against strong fixed features,
diagnoses JEPA coordinates using unsupervised and explicitly supervised corrections,
and tests the conditional incident-evidence bound. Results will appear in
[interaction confirmation](reports/REUSABLE_INTERACTIONS_CONFIRMATORY.md),
[JEPA diagnostics](reports/JEPA_RECOVERY_DIAGNOSTICS.md), and
[identifiability validation](reports/INTERACTION_IDENTIFIABILITY_VALIDATION.md).

The [regularization-strength sweep](reports/DISENTANGLEMENT_WEIGHT_SWEEP_RESULTS.md)
tests whether stronger joint disentanglement improves factor separation and
unseen-interaction prediction. It compares the full weight grid against post-hoc
recovery in historical/original worlds and sparse/dense controls. See the
[protocol](protocols/DISENTANGLEMENT_WEIGHT_SWEEP_PROTOCOL.md) for gradient calibration,
independent signal safeguards, and selection without downstream labels.

The [next three-seed campaign](protocols/NEXT_CAMPAIGN_PROTOCOL.md) tests joint disentanglement,
controlled factor distortions, and reusable functions present in original JEPA
observations. It compares learned functions with fixed dictionaries and examines
prediction versus accessibility. The five results pages are
[joint training](reports/JOINT_DISENTANGLEMENT_RESULTS.md),
[distortion](reports/FACTOR_DISTORTION_RESULTS.md),
[self-supervised reuse](reports/SELF_SUPERVISED_REUSE_RESULTS.md),
[learned versus fixed](reports/LEARNED_VS_FIXED_RESULTS.md), and
[objectives](reports/OBJECTIVE_ACCESSIBILITY_RESULTS.md). Larger runs await smoke-result review.


The [reusable-interaction pilot](reports/REUSABLE_INTERACTIONS_RESULTS.md) follows the
[new observable-prediction handoff](../resources/reusable_interactions_handoff.md).
It tests whether shared scalar functions learned from five observed pairs help
read out five absent pairs, with fixed dictionaries and a generic prediction
head as controls. See its [protocol](protocols/REUSABLE_INTERACTIONS_PROTOCOL.md).

The [order-generalization study](reports/ORDER_GENERALIZATION_RESULTS.md) carries out
Stages 0 and 1 of the [new handoff](../resources/order_handoff.md): exact controls,
then fixed interaction dictionaries on fresh five-factor JEPA encoders. Its
[protocol](protocols/ORDER_GENERALIZATION_PROTOCOL.md) compares order control against strong
fixed pairwise features, with downstream labels restricted to one sign-parity
half and unlabeled pretraining covering both halves. Neural interaction heads
and encoder adaptation are deferred. Across twenty fresh seeds, the selected
spectral heads failed to fit the primary smooth tasks and did not improve over
strong fixed pairwise features; see the results before extending this campaign.

The preceding [interaction-head handoff](../resources/interaction_handoff.md) holds
JEPA and label-free factor recovery fixed. It asks how three additional features
should expose six pairwise products to **linear** readouts. See the
[fixed protocol](protocols/INTERACTION_PROTOCOL.md) and [results](reports/INTERACTION_RESULTS.md).
This changes the readout question from the older quadratic-probe campaigns below;
it does not retrain encoders or compare recovery methods.

The goal is a precise contribution to **what makes a learned representation
good**: do JEPA objectives retain factors in a form that makes their interactions
cheap to read out? This experiment separates three claims:

- **A:** objective choice changes low-degree accessibility at comparable marginal quality.
- **B:** recovering axes reduces the labels needed by sparse interaction readouts.
- **C:** higher-order observation statistics identify axes under explicit assumptions.

Neither factor recovery nor a successful product probe establishes compositional
computation. Population-optimum guarantees do not automatically apply to these
finite neural-network runs. The [handoff](../resources/handoff.md) defines the task;
the [research note](../resources/objectives_axes_interactions.pdf) supplies context.

**Completed pilot:** [conclusions and measured results](reports/REPORT.md). The Slurm run
contains 108 trained encoders with complete frozen recovery and probe evaluations.

**Completed [audit follow-up](reports/FOLLOWUP.md):** the original nonlinear benchmark exposes an injective linear
block `AZ`, so axis recovery from a learned encoder does not establish that JEPA
helps. The [paired baseline protocol](../configs/followup.json) adds PCA on that
block and PCA on all coordinates, plus sparse/dense dependency controls. It
reuses frozen encoders and does not resolve the objective/Gaussianity confound.
Linear-block PCA plus recovery beats the tested learned encoders in mean
reconstruction error; DSReg succeeds on sparse-dependency controls. Slurm job
**4650252** completed the 27 follow-up runs in 66 seconds with all 15 tests passing.

The [completed nonlinear pilot](reports/NONLINEAR_RESULTS.md) uses an invertible two-layer nonlinear renderer with
provably no affine latent readout. Its [fixed protocol](protocols/NONLINEAR_PROTOCOL.md)
compares paired and shuffled JEPA against unpaired autoencoders, PCA, ICA with
Gaussianization and kernel PCA. Launch it with
`sbatch Accessibility/slurm/nonlinear.slurm`; it does not rerun the old campaign.
Paired JEPA beats shuffled correspondence, while its lower mean error than the
best observation-only baseline remains inconclusive across three seeds.

The [twenty-seed validation protocol](protocols/VALIDATION_PROTOCOL.md) follows the
[new experimental handoff](../resources/validation_handoff.md): reliability with a
Deep CCA baseline, automatic anchors with/without the engineered observation,
and exact-code sparse/dense controls with globally present/absent third-order
signal. [Anchor-removal identifiability](reports/ANCHOR_REMOVAL_IDENTIFIABILITY.md)
states the invertibility and paired-model assumptions separately from what the
finite recovery method can achieve. In this follow-up, A denotes reliability
and D denotes frozen downstream curves; the older pilot labels above are historical.

**Completed [twenty-seed results](reports/VALIDATION_RESULTS.md):** recovery reliably
helps sparse readouts, but JEPA+recovery (0.295) and ICA+recovery (0.306) remain
statistically unresolved. Automatic anchors retain 78% of the designated-anchor
benefit when the engineered coordinate is available, with a smaller gain after
its removal. Zero-H3 controls expose the recovery boundary; DSReg remains strong
on sparse footprints. All 480 final evaluations and 25 tests passed.

```bash
# Each array task is one fresh seed; at most two GPU tasks run together.
sbatch Accessibility/slurm/validation_train.slurm
# Replace TRAIN_JOB_ID with that submission's ID.
sbatch --dependency=aftercorr:TRAIN_JOB_ID \
  --export=ALL,OUTPUT=Accessibility/results/validation_TRAIN_JOB_ID,PHASE=B \
  Accessibility/slurm/validation_recovery.slurm
sbatch --export=ALL,OUTPUT=Accessibility/results/validation_TRAIN_JOB_ID,PHASE=C \
  Accessibility/slurm/validation_recovery.slurm
# Once all three arrays finish:
python Accessibility/scripts/report_validation.py \
  --input Accessibility/results/validation_TRAIN_JOB_ID
```

Recovery tasks request CPUs only, in either eligible Slurm partition. Raw results,
checkpoints and audit ZIPs remain gitignored. The fixed campaign does not select
away negative-control failures or change its budget after viewing results.

For a smaller independent audit of the completed follow-up:

```bash
python Accessibility/scripts/export_audit.py --compact \
  --followup Accessibility/results/followup_4650252 \
  --output Accessibility/exports/Accessibility_followup_compact.zip
```

The verified compact archive is 4.9 MB and includes all 27 follow-up runs and
the 36 original nonlinear-world checkpoint/recovery/probe runs needed by its
paired comparisons. It excludes unrelated experiments, reference PDFs and
duplicated expanded tables. Both repository dependencies are included. Its
README distinguishes the complete follow-up audit from the older 108-run report.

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

[run.slurm](../slurm/run.slurm) requests account `compute2-myu`, partition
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

To run only the bounded audit follow-up (no encoder training):

```bash
sbatch Accessibility/slurm/followup.slurm
"$PYTHON" Accessibility/scripts/report_followup.py --input Accessibility/results/followup_JOBID
```

The CPU Slurm job runs 12 PCA fits (two worlds, two observation blocks, three
seeds), replays three frozen logdet MLPs, and runs 12 constructed dependency
controls. It inherits the GPU manifest's normalization, recovery and evaluation
sample counts, split names, seeds, task pairs, label noise and all label budgets.
PCA is fitted only on the 4,096-example recovery normalization split; learned
encoders additionally consumed their original pretraining data. Thus recovery
and evaluation budgets are matched, not total pretraining compute or exposure.
Both PCA variants are whitened and use the known dimension `d`. Selecting `AZ`
uses knowledge of the observation block boundary; full-observation PCA does not.
Both recovery pipelines still use the designated observable anchor coordinate.

Dependency controls supply `h=ZQ` exactly and compare
`X=(A f(Z),t(Z))`, with `f_i(z)=0.7z+0.1z^3`. Sparse `A` has two private rows
per factor; dense `A` stacks two orthogonal matrices. Both satisfy `AᵀA=I`, so
block norms, conditioning and information are matched. Each nonzero derivative
has a factor-specific quadratic term, preventing functional cancellation in
both layouts. Sparse footprints differ; dense footprints coincide. The cubic
anchor is the original one; the negative control uses
`t(Z)=sum_i w_i[Z_i+(Z_i²−1)/2]`, with independent derivative functions but zero
population Hermite-3 signal. Higher-order recovery uses only this designated
anchor, even though other coordinates contain nonlinear structure. These are
assumption controls with supplied orthogonal codes, not learned-encoder results.

DSReg is evaluated at the original 150 steps × 2 restarts and separately at
1,000 steps × 8 restarts, with the same 128 anchors, 128 neighbors and training
pool. Raw observation units are retained. Wall times and independent held-out
L1 scores are recorded; labels never select an optimizer budget or restart.
The vendored theorem concerns support count at a population optimum; its L1
surrogate, estimated Jacobians and finite optimizer have no such certificate.
See the pinned [support assumptions](../../CompositionalMVP/vendor/dsreg/lean/DSReg/Support.lean)
and [identifiability statement](../../CompositionalMVP/vendor/dsreg/lean/DSReg/Identifiability.lean).

## What is implemented

[gpu_pilot.json](../configs/gpu_pilot.json) fixes three seeds, linear and three-hidden-layer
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
- [comparison.json](../reproduction/comparison.json): eight successful numerical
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
