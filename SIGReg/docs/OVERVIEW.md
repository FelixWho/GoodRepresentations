# SIGReg research overview

Research for Guarantees of Machine Learning, Fall 2026. This strand asks:
**Can LeJEPA's random-slice Gaussian regularizer favor a representation that
suppresses some of the information shared between two views?**

LeJEPA learns a representation by bringing two views of the same object closer
while encouraging the representations to follow a standard Gaussian. Its
SIGReg regularizer checks Gaussianity along random one-dimensional directions.
Here, we study that trade-off in controlled settings where every input factor
is known: paired Gaussian data with linear encoders, and rendered images with
fully trainable nonlinear convolutional encoders.

**Current proposal: [adaptive sampling that preserves the spectral anti-collapse force](PRECISION_SAMPLING.md).**
One failure mechanism and one specified algorithm: random compression can remove
a spectral barrier, while persistent precision sampling targets the full
spectral gradient. Includes a sharp collapse theorem, a coupled learning-dynamics
proof in a controlled model, and an explicit prior-art audit.

**Nonlinear theorem: [selective collapse under the actual SIGReg objective](../theory/NONLINEAR_SIGREG_COLLAPSE.md).**
A separate sufficient condition makes every optimum over a broad Lipschitz
encoder class ignore the weaker factors while remaining nonconstant. This
extends factor-removal theory beyond linear encoders, with a different weight
regime and an explicit distinction between intrinsic dimension and covariance rank.

The earlier [nonlinear theory review](THEORY_RESEARCH_DIRECTIONS.md)
is retained as background. Its folding example is a limitation of geometry-only
guarantees, not a failure when the erased feature is an intended nuisance.

**New: [nonlinear images and downstream prediction costs](NONLINEAR_AND_DOWNSTREAM.md).**
The follow-up adds 34 CNN runs and downstream evaluation of 20 saved linear
encoders. It measures held-out factor-prediction MSE, including whitening,
larger nonlinear probes, and controlled representation noise.

## What we found

In the linear Gaussian model, the complete random-slice objective can favor selective
dimensional collapse. A theorem gives sufficient conditions for exact collapse
at every global optimum. Unrestricted training exhibits selective near-collapse
across seeds, dimensions, rotations, initializations, and optimizers.

The original linear campaign contains **140 runs and 1,584,000 optimizer steps**.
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
dimensions. The objective is $J=\mathrm{MSE}_{\rm views}/4+ [\lambda/(1-\lambda)]R$, where $R$ is the batch-scaled Epps–Pulley
Gaussianity statistic. Only its alignment component is a scaled MSE; the
full objective is neither MSE nor MAE. Lower objective does not necessarily
mean better information retention. The [metric guide](METRICS.md)
defines the units, normalizations, and uncertainty of every reported measure.

The spectral control applies the same one-dimensional statistic along
eigenvectors of the known population covariance. In every main seed pair, the
more suppressed representation scores better under the random-slice objective.
Larger batches and stronger regularization restore substantial factor variance.
See the [empirical report](../EMPIRICAL_REPORT.md) for uncertainty, controls,
and optimization gaps.

The original results above concern a **linear Gaussian model**. Participation ratio is not
algebraic rank, and tiny nonzero singular values alone do not prove information
loss under a noiseless inverse. The new controlled-image experiments extend the
empirical evidence; they do not extend the global-minimizer theorem to nonlinear
networks. Natural-image validation and a novelty claim remain open.

## Where to start

| If you want to… | Read |
|---|---|
| Understand the chosen contribution, algorithm, guarantees, and prior art | [Precision sampling proposal](PRECISION_SAMPLING.md) |
| Read the nonlinear SIGReg factor-removal theorem and its conditions | [Nonlinear collapse proof](../theory/NONLINEAR_SIGREG_COLLAPSE.md) |
| Read the failure modes in plain language, with proofs in the same file | [Failure modes and proofs](FAILURE_MODES.md) |
| Read the earlier nonlinear counterexamples and their limits | [Nonlinear theory background](THEORY_RESEARCH_DIRECTIONS.md) |
| See nonlinear CNN experiments and measured prediction costs | [New research update](NONLINEAR_AND_DOWNSTREAM.md) |
| Understand the background papers in plain language | [Paper guide](../../papers/README.md) |
| Identify a number, axis, or error bar | [Metric guide](METRICS.md) |
| Understand the model, objective, and terminology | [Model guide](MODEL.md) |
| Assess the empirical evidence | [Empirical report](../EMPIRICAL_REPORT.md) |
| Understand the mathematical guarantees | [Theory guide](THEORY.md), then the [proof](../theory/main.tex) |
| Run or modify an experiment | [Reproduction guide](REPRODUCING.md) |
| Find the relevant implementation | [Code map](../README.md) |
| Inspect saved runs and their provenance | [Results index](../results/README.md) |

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
The [reproduction guide](REPRODUCING.md) also gives direct Python
commands and explains how to rerun the full campaign.
