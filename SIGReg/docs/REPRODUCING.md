# Reproducing the experiments

All commands below run from the repository root. Data are generated during
training; no dataset download is needed. CPU execution is sufficient. Start with
the saved [empirical report](../EMPIRICAL_REPORT.md) if you want the results
without rerunning training.

## Set up Python

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r SIGReg/requirements.txt
```

The saved main campaign used Python 3.14.7, NumPy 2.5.4, SciPy 1.18.1, and
PyTorch 2.15.0 on CPU, with one PyTorch thread per worker. Matplotlib 3.11.2
rendered the figures. `requirements.txt` gives dependency ranges rather than
an exact environment lock; other environments can run the code but may differ
numerically. Each campaign's `plan.json` records the versions used for training.

The Makefile defaults to `.venv/bin/python`. With another environment, use
`make PYTHON=python test`, for example. All workflows also have direct Python
commands below.

## Check the implementation

```bash
make test
# Equivalent:
python -m unittest discover -s SIGReg -p 'test_*.py' -v
```

The twenty tests cover derivatives, the finite-batch expectation against
empirical samples, quadrature, normalization, spectral gradients, spherical
sensitivity, theorem constants, restricted asymptotics, rotation invariance,
the image renderer, CNN gradients, feature preprocessing, and downstream probes.

For an end-to-end workflow check:

```bash
make smoke
```

This trains both methods at dimension 32 for 200 steps and plots their results.
The output is a fresh timestamped directory under `SIGReg/results/local/`.
Use `make smoke RUN_DIR=SIGReg/results/local/my-smoke` to choose a name. The
trainer refuses an output directory that already contains a run manifest.
A smoke run is too short to reproduce the headline result.

## Nonlinear images and downstream evaluation

The [nonlinear/downstream update](../NONLINEAR_AND_DOWNSTREAM.md#reproduce-or-inspect-the-evidence)
gives commands for the new studies. The image campaign has 24 runs in its
original plan and 10 additional replication runs. Each saved run includes
source snapshots, encoder checkpoints, and independent evaluation features.
The linear downstream study reads the 20 existing main-setting checkpoints
without retraining the encoders.

To rebuild just the nonlinear image report and figure from saved results:

```bash
python SIGReg/nonlinear_report.py
```

The larger-probe [report](../results/nonlinear_images_20261101/large_probe_followup/REPORT.md),
[warm-start extension](../results/nonlinear_images_20261101/large_probe_followup/EXTENSION_REPORT.md),
and [transfer diagnostic](../results/nonlinear_images_20261101/large_probe_followup/TRANSFER_REPORT.md)
each give their own reproduction command. These follow-ups fit or evaluate
downstream decoders on frozen CNNs.

## Regenerate the original linear report without training

```bash
make report
```

This regenerates the original linear campaign summaries, seven figure pairs (PNG/PDF),
and `SIGReg/EMPIRICAL_REPORT.md` from saved results. It includes the earlier
training diagnostics and restricted sweep. It does not retrain or rerun the
independent validation. `make figures` regenerates those summaries and figures
without the Markdown report. Direct commands are:

```bash
python SIGReg/analyze_campaign.py
python SIGReg/analyze_campaign.py --directory SIGReg/results/empirical_followups --no-plots
python SIGReg/plot_results.py --training SIGReg/results/empirical_d128_n32
python SIGReg/plot_results.py --training SIGReg/results/expected_d128
python SIGReg/plot_results.py --sweep SIGReg/results/sweep.csv
python SIGReg/report_campaign.py
```

The report is generated; change `report_campaign.py` for persistent wording
changes. The model, theory, and reproduction guides are maintained directly.

## Run an individual paired experiment

This example uses the main setting for one seed and writes to a new directory:

```bash
python SIGReg/sigreg_full_matrix.py \
  --d 128 --batch-sizes 32 --seeds 0 \
  --steps 12000 --slices 64 --lr .003 --min-lr-ratio .01 \
  --log-every 500 --log-directions 1024 --eval-directions 65536 \
  --output SIGReg/results/local/paired-example
python SIGReg/plot_results.py --training SIGReg/results/local/paired-example
```

Both methods run by default. Useful variations include `--rotate-input`,
`--initialization gaussian`, `--initialization spectral`,
`--optimizer sgd --lr .1`, and `--loss-mode expected --double`.
Use `--help` for the full argument list. An expected-loss random-slice run still
samples directions; it only integrates out the minibatch.

The individual trainer saves `manifest.json`. The campaign runner instead saves
`plan.json` and different filenames, so its outputs use `analyze_campaign.py`
rather than `plot_results.py`.

## Reproduce the main campaign

The main plan has 131 runs; its nine adaptive follow-ups bring the total to 140.
Together they used about 102 minutes of summed per-run training time on the
original machine. Parallel execution overlaps some of this time; evaluation,
process startup, and machine differences affect elapsed time.

To reproduce only the twenty main replication runs in a fresh directory:

```bash
python SIGReg/empirical_campaign.py --workers 2 --groups anchor \
  --output SIGReg/results/local/campaign
python SIGReg/analyze_campaign.py --directory SIGReg/results/local/campaign
```

The complete plan is recorded even when `--groups` selects a subset. Analysis
reports the remaining planned runs as missing. Resume the same directory
without `--groups` to complete the rest:

```bash
python SIGReg/empirical_campaign.py --workers 2 \
  --output SIGReg/results/local/campaign
python SIGReg/followup_experiments.py --workers 2 \
  --parent SIGReg/results/local/campaign \
  --output SIGReg/results/local/followups
```

Resume verifies the complete configuration, recorded package versions, source
hashes, and checkpoint presence. If the plan, environment, or core code changes,
choose a fresh output directory. The follow-ups require the parent plan and
matching core source. They intentionally reuse the parent seeds to investigate
specific convergence questions.

For the new complete campaign, regenerate the independent checks and report:

```bash
python SIGReg/validate_empirical.py \
  --directory SIGReg/results/local/campaign --batches 2048
python SIGReg/compare_checkpoint.py \
  SIGReg/results/local/campaign/expected_double_random_seed*.json \
  --output SIGReg/results/local/campaign/paired_benchmarks.json
python SIGReg/analyze_campaign.py --directory SIGReg/results/local/campaign
python SIGReg/analyze_campaign.py --directory SIGReg/results/local/followups --no-plots
python SIGReg/report_campaign.py \
  --directory SIGReg/results/local/campaign \
  --followups SIGReg/results/local/followups \
  --output SIGReg/results/local/EMPIRICAL_REPORT.md
```

The report requires all 140 planned runs and both validation outputs. The
independent validation generates fresh data and computes the empirical statistic
with a separate NumPy implementation. The paired benchmark check compares the
three float64 models with a restricted witness using common directions; it does
not certify unrestricted global optimality.

## Recompute the mathematical checks

```bash
make audit
# Equivalent:
python SIGReg/audit.py --output SIGReg/results/local/audit.json

python SIGReg/sweep.py --output SIGReg/results/local/sweep.csv
python SIGReg/plot_results.py --sweep SIGReg/results/local/sweep.csv

python SIGReg/sweep.py --dimensions 128 --batch-sizes 32 128 \
  --lambdas .05 .2 --fractions .25 .5 .75 --rho-good .4 .6 .8 \
  --output SIGReg/results/local/sensitivity.csv
```

The first sweep produces 378 restricted fits and the sensitivity sweep produces
72. These optimize two variances, not arbitrary encoder matrices. The original
`simple_failure.py` uses sampled beta variables and is retained as an exploratory
prototype; the current audit uses deterministic quadrature.

## Output and interpretation

Use the [metric guide](METRICS.md) to decode output numbers. In the original
trainer's console, `Vg`/`Vb` are per-factor retained variances, `rank` is
participation ratio, and `Jrandom`/`Jspectral` are composite objectives,
$\mathrm{MSE}_{\rm views}/4+\beta R$. The `+/-` attached to
`Jrandom` is one directional Monte Carlo standard error, not seed SD.
The core trainer and its recorded source hashes remain unchanged by the
presentation updates, so existing campaign provenance checks still apply.

The [results index](../results/README.md) maps every saved experiment group,
explains JSON and checkpoint fields, and separates reference results from local
runs. `SIGReg/results/local/` is ignored by Git. Put deliberately retained new
research results in a named directory outside `local/` and document their
configuration and purpose.

The trainer and `Model()` have different defaults, and the main campaign
specifies its own settings. Use the documented commands or saved plan rather
than assuming that invoking a script with no arguments reproduces the report.
