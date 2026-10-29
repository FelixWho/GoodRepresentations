# GoodRepresentations

Research for Guarantees of Machine Learning, Fall 2026. The current project asks:
**Can LeJEPA's random-slice Gaussian regularizer favor a representation that
suppresses some of the information shared between two views?**

LeJEPA learns a representation by bringing two views of the same object closer
while encouraging the representations to follow a standard Gaussian. Its
SIGReg regularizer checks Gaussianity along random one-dimensional directions.
Here, we study that trade-off in a controlled setting where every input factor
is known: paired Gaussian data and a fully trainable linear encoder.

## What we found

In this model, the complete random-slice objective can favor selective
dimensional collapse. A theorem gives sufficient conditions for exact collapse
at every global optimum. Unrestricted training exhibits selective near-collapse
across seeds, dimensions, rotations, initializations, and optimizers.

The empirical campaign contains **140 runs and 1,584,000 optimizer steps**.
In the main setting, with dimension $128$ and batch size $32$, ten paired
seeds give:

| Metric (mean over ten training seeds) | Random slicing | Matched spectral control |
|---|---:|---:|
| Weaker-factor retained variance, $V_b$ (squared representation units) | 0.00528 | 0.48578 |
| Participation ratio, maximum 128 | 56.88 | 125.38 |
| Expected random-slice objective, $J_{\rm random}$ (lower is better) | 0.21339 | 0.26085 |

**These are different metrics, not three prediction errors.** Retained
variance measures squared encoder gain for unit-variance input factors:
1 is the orthogonal-encoder baseline and near 0 indicates suppression.
Participation ratio measures how evenly output variance is spread across
dimensions. The objective is $J=\operatorname{MSE}_{\rm views}/4+ [\lambda/(1-\lambda)]R$, where $R$ is the batch-scaled Epps–Pulley
Gaussianity statistic. Only its alignment component is a scaled MSE; the
full objective is neither MSE nor MAE. Lower objective does not necessarily
mean better information retention. The [metric guide](SIGReg/docs/METRICS.md)
defines the units, normalizations, and uncertainty of every reported measure.

The spectral control applies the same one-dimensional statistic along
eigenvectors of the known population covariance. In every main seed pair, the
more suppressed representation scores better under the random-slice objective.
Larger batches and stronger regularization restore substantial factor variance.
See the [empirical report](SIGReg/EMPIRICAL_REPORT.md) for uncertainty, controls,
and optimization gaps.

These results concern a **linear Gaussian model**. Participation ratio is not
algebraic rank, and tiny nonzero singular values alone do not prove information
loss under a noiseless inverse. Nonlinear image experiments and a novelty claim
remain open. The theorem's sufficient condition and empirical training results
are separate forms of evidence.

## Where to start

| If you want to… | Read |
|---|---|
| Understand the background papers in plain language | [Paper guide](papers/README.md) |
| Identify a number, axis, or error bar | [Metric guide](SIGReg/docs/METRICS.md) |
| Understand the model, objective, and terminology | [Model guide](SIGReg/docs/MODEL.md) |
| Assess the empirical evidence | [Empirical report](SIGReg/EMPIRICAL_REPORT.md) |
| Understand the mathematical guarantees | [Theory guide](SIGReg/docs/THEORY.md), then the [proof](SIGReg/theory/main.tex) |
| Run or modify an experiment | [Reproduction guide](SIGReg/docs/REPRODUCING.md) |
| Find the relevant implementation | [Code map](SIGReg/README.md) |
| Inspect saved runs and their provenance | [Results index](SIGReg/results/README.md) |

## Try it locally

Run these commands from the repository root. The experiments generate synthetic
data; no dataset download or GPU is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r SIGReg/requirements.txt
make test
make smoke
```

`make smoke` trains both methods briefly and produces a diagnostic plot in a
new directory under `SIGReg/results/local/`. It checks the workflow; the short
run is not a replication of the main result. `make help` lists the other commands.
The [reproduction guide](SIGReg/docs/REPRODUCING.md) also gives direct Python
commands and explains how to rerun the full campaign.

## Repository layout

```text
papers/
  README.md              Plain-language guide to the four local papers
  *.pdf                  Source papers
SIGReg/
  README.md              Code map and experiment workflow
  EMPIRICAL_REPORT.md    Main results, generated from saved runs
  docs/                  Metrics, model, theory, reproduction, initial experiments
  theory/main.tex        Formal theorem and proof
  objective.py           Expected objective and deterministic benchmarks
  sigreg_full_matrix.py  Unrestricted linear encoder training
  empirical_campaign.py Main experiment plan and runner
  results/               Saved evidence, checkpoints, figures, and index
```

The [LeJEPA paper](https://arxiv.org/abs/2511.08544) provides the method being
studied. Source comparisons and unresolved research questions are recorded in
the [theory guide](SIGReg/docs/THEORY.md).
