# SIGReg code and experiment guide

This directory studies selective dimensional collapse under LeJEPA's
alignment–SIGReg objective, first in a linear Gaussian model and then in
controlled nonlinear image encoders. Start with the
[research overview](docs/OVERVIEW.md) for the question and main finding.

The [metric guide](docs/METRICS.md) explains every plotted/reported quantity,
its units, normalization, and error bars. The [model guide](docs/MODEL.md)
defines the mathematics. The
[empirical report](EMPIRICAL_REPORT.md) contains the main 140-run result, and the
[theory guide](docs/THEORY.md) explains what the proof establishes. Commands live
in the [reproduction guide](docs/REPRODUCING.md); saved outputs are described in
the [results index](results/README.md).

The [nonlinear and downstream update](docs/NONLINEAR_AND_DOWNSTREAM.md) adds actual
held-out prediction MSEs, separates conditioning from information loss, and
links the new reproducible studies.

The [current precision-sampling proposal](docs/PRECISION_SAMPLING.md) develops one
specific failure and algorithm, with complete proofs and a prior-art audit.
The earlier [theory review](docs/THEORY_RESEARCH_DIRECTIONS.md) remains background
on nonlinear redundancy, folding, and their semantic limitations.

The [direct nonlinear SIGReg theorem](theory/NONLINEAR_SIGREG_COLLAPSE.md)
now establishes selective factor removal over a broad Lipschitz encoder class,
under a different sufficient condition from the original linear theorem.

## Code map

### Objective and training

| File | Responsibility |
|---|---|
| [objective.py](objective.py) | Model parameters, expected finite-batch Epps–Pulley statistic, beta quadrature, theorem certificates, two-variance optimization, population evaluation |
| [sigreg_full_matrix.py](sigreg_full_matrix.py) | PyTorch training of every entry of a dense encoder matrix; empirical or analytic-batch losses; random or spectral directions |
| [test_objective.py](test_objective.py) | Twelve tests of formulas, estimator normalization, gradients, quadrature, theorem constants, asymptotics, and rotations |
| [figure6.py](figure6.py) | LeJEPA Figure 6: directly optimize an X-shaped sample cloud with six sliced Gaussianity tests |

Run `.venv/bin/python SIGReg/figure6.py` from the repository root. It saves
`figure6.png`, `samples.npz`, and `metrics.json` under
`SIGReg/results/local/figure6_paper_d128_n100/`. Defaults match the
[official figure script](https://github.com/galilai-group/lejepa/blob/main/figures/nonparametric_example.py):
dimension 128, 10 slices, 1,520 Adam steps, learning rate 0.1, seed 0, and X offset 1.
Use `--d 1024` for Figure 6's main setting, `--n 500` or `--n 1000` to vary
sample size, and `--shift 0` for standard Gaussian marginals. The CDF statistics
use the upstream scaling and tail approximation. Earlier `figure6*` outputs
without `paper` in the directory name used the initial reconstruction settings.

### Nonlinear images and downstream evaluation

| File | Responsibility |
|---|---|
| [linear_downstream.py](linear_downstream.py) | Evaluate saved linear checkpoints with population noise risk and validation-selected downstream probes |
| [nonlinear_images.py](nonlinear_images.py) | Render paired blob images, train all CNN layers, and save independent evaluation features |
| [nonlinear_campaign.py](nonlinear_campaign.py), [nonlinear_replication.py](nonlinear_replication.py) | Fixed original image campaign and separately planned extra seed pairs |
| [image_probes.py](image_probes.py), [image_probe_followup.py](image_probe_followup.py) | Train-only feature transforms, ridge/MLP probes, and the larger-label follow-up |
| [validate_nonlinear_images.py](validate_nonlinear_images.py) | Invert the image renderer and independently check the empirical score with NumPy |
| [nonlinear_report.py](nonlinear_report.py) | Validate provenance and regenerate image-study tables and figures |
| [test_nonlinear_images.py](test_nonlinear_images.py), [test_image_probes.py](test_image_probes.py) | Eight renderer, gradient, preprocessing, and probe checks |

### Experiment plans and validation

| File | Responsibility |
|---|---|
| [empirical_campaign.py](empirical_campaign.py) | Frozen main plan of 131 training runs, paired seeds, checkpointing, and guarded resume |
| [followup_experiments.py](followup_experiments.py) | Nine adaptive checks for batch size exceeding dimension and convergence at dimension 512 |
| [validate_empirical.py](validate_empirical.py) | Independent NumPy data generation and empirical characteristic-function evaluation of trained models |
| [compare_checkpoint.py](compare_checkpoint.py) | Precise common-direction comparison against the restricted benchmark and a floating-point underflow audit |
| [audit.py](audit.py) | Deterministic theorem constants, restricted optima, and asymptotic checks |
| [sweep.py](sweep.py) | Parameter sweeps within the two-variance family |

### Summaries and presentation

| File | Responsibility |
|---|---|
| [analyze_campaign.py](analyze_campaign.py) | Reads a campaign `plan.json`, summarizes all completed runs, and produces figures |
| [report_campaign.py](report_campaign.py) | Generates `EMPIRICAL_REPORT.md` from complete main and follow-up campaigns plus validation outputs |
| [plot_results.py](plot_results.py) | Plots individual trainer runs described by `manifest.json`, or restricted sweep CSVs |
| [theory/main.tex](theory/main.tex) | Formal proof and bibliography |
| [PRECISION_SAMPLING.md](docs/PRECISION_SAMPLING.md) | Chosen algorithm-and-theory proposal, intuitive explanation, scope, and prior art |
| [theory/SLICED_BARRIER_PROOF.md](theory/SLICED_BARRIER_PROOF.md), [theory/PRECISION_SAMPLER_PROOF.md](theory/PRECISION_SAMPLER_PROOF.md) | Sharp sliced-loss collapse theorem and coupled sampler convergence proofs |
| [theory/check_sliced_barrier.py](theory/check_sliced_barrier.py), [theory/check_precision_sampler.py](theory/check_precision_sampler.py) | Reproducible formula and population-dynamics checks; these do not train image encoders |
| [theory/NONLINEAR_SIGREG_COLLAPSE.md](theory/NONLINEAR_SIGREG_COLLAPSE.md), [theory/check_nonlinear_sigreg.py](theory/check_nonlinear_sigreg.py) | Nonlinear conditional-averaging theorem, interval-certified constants, and an independent finite-batch check |
| [simple_failure.py](simple_failure.py) | Original exploratory two-variance script; retained for history, superseded by `audit.py` for deterministic benchmarks |

The scripts run directly from the repository root; this is a research codebase,
not an installed Python package. Command-line entry points support
`python SIGReg/<script>.py --help`. `objective.py` is an imported library, tests
run through `unittest`, and the original exploratory script runs immediately.

## How the pieces fit together

`objective.py` supplies the common model and population evaluation.
`sigreg_full_matrix.py` trains a matrix and returns its metrics and history.
The two campaign runners call that trainer for their planned configurations.
`analyze_campaign.py` summarizes those saved runs; `report_campaign.py` combines
the summaries and independent checks into the main report. Plotting and report
generation do not train models.

Use `plot_results.py` for the individual trainer's `manifest.json` format and
`analyze_campaign.py` for the campaign's `plan.json` format. These are distinct
output formats; the [results index](results/README.md) explains both.

The trainer's CLI defaults describe the original exploratory experiment. The
main campaign specifies its own learning rate, training duration, and evaluation
precision. Use the named campaign groups to reproduce the report exactly.

## Working on the code

Run `make test` after changes to the objective or training implementation.
The saved campaign records hashes of `objective.py` and
`sigreg_full_matrix.py`; changing either requires a fresh output directory.
Use `SIGReg/results/local/` for new exploratory runs. The shipped evidence is
kept at stable paths so its figures, reports, and provenance remain connected.

Edit `report_campaign.py` to change generated report wording, then run
`make report`. Edit the guides in `docs/` directly. Earlier results and their
settings are preserved in [Initial experiments](docs/INITIAL_EXPERIMENTS.md).

Markdown targets GitHub: use `$...$` for inline math and `$$` on separate
lines for display math. Use `\mathrm{MSE}`, `\mathrm{Unif}`, and
`\mathrm{tr}` for these names; GitHub rejects the `\operatorname` macro.
Run `make check-docs` after documentation edits. It checks delimiters and
GitHub's known blocked macros offline; `make report` also runs it before
and after generation. This check does not replace a browser rendering check.
