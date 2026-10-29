# SIGReg code and experiment guide

This directory studies selective dimensional collapse under LeJEPA's
alignment–SIGReg objective in a linear Gaussian model. Start with the
[repository overview](../README.md) for the question and main finding.

The [metric guide](docs/METRICS.md) explains every plotted/reported quantity,
its units, normalization, and error bars. The [model guide](docs/MODEL.md)
defines the mathematics. The
[empirical report](EMPIRICAL_REPORT.md) contains the main 140-run result, and the
[theory guide](docs/THEORY.md) explains what the proof establishes. Commands live
in the [reproduction guide](docs/REPRODUCING.md); saved outputs are described in
the [results index](results/README.md).

## Code map

### Objective and training

| File | Responsibility |
|---|---|
| [objective.py](objective.py) | Model parameters, expected finite-batch Epps–Pulley statistic, beta quadrature, theorem certificates, two-variance optimization, population evaluation |
| [sigreg_full_matrix.py](sigreg_full_matrix.py) | PyTorch training of every entry of a dense encoder matrix; empirical or analytic-batch losses; random or spectral directions |
| [test_objective.py](test_objective.py) | Twelve tests of formulas, estimator normalization, gradients, quadrature, theorem constants, asymptotics, and rotations |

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
