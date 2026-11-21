# GoodRepresentations

## Research goal: what makes a learned representation good?

**We are trying to find a feasible, theoretically meaningful wedge into this
fundamental question.** Our focus is self-supervised representation learning,
particularly JEPA/LeJEPA: which mathematically well-defined properties make a
representation useful, and what can training objectives guarantee about them?

Disentanglement, compositionality, interaction structure, and accessibility of
information are candidate properties. We do not need to solve compositionality
in full or establish that every useful representation must disentangle its
variables. A narrow, rigorous result that improves our understanding is a success.

The desired contribution combines a precise, testable hypothesis, a theorem or
counterexample, and a practical consequence such as a regularizer or an improved
evaluation criterion. Formalization is the main bottleneck. We favor a small
but consequential insight over an ambitious objective with unclear guarantees.

The preferred next direction is to characterize what LeJEPA objectives do or do
not guarantee at the population optimum, then identify a minimal useful
structural constraint. Connecting approximate factor recovery to generalization
on unseen combinations is another candidate. Begin with one mathematical question
and a minimal experiment; existing proposals do not determine the next project.

The repository contains three related research strands:

- **[SIGReg](SIGReg/README.md):** information preservation, selective collapse,
  and the consequences of Gaussian regularization.
- **[CompositionalMVP](CompositionalMVP/README.md):** exploratory tests of factor
  recovery, interaction accessibility, and reusable computation, with their
  limitations and open questions.
- **[Accessibility](Accessibility/README.md):** Slurm experiments separating
  JEPA objective effects, unlabeled axis recovery and sparse interaction
  label efficiency, with the supplied synthetic reproductions kept separately.

[AGENTS.md](AGENTS.md) records the research priorities and working principles
for future agents, including the preferred training setting and novelty checks.

## Saved artifacts

The repository retains source code, research notes, reports, figures, configurations,
and numerical result summaries. On November 21, 2026, generated datasets, model
checkpoints, and prediction caches were removed to keep the repository pushable.
The removal inventory is in [ARTIFACT_CLEANUP.json](ARTIFACT_CLEANUP.json).
Small previously published SIGReg reference arrays and test fixtures are retained.

Historical reports still describe their original runs. Replaying removed
checkpoints, resuming those runs, or auditing their raw arrays requires regenerating
the artifacts using the saved source and configurations. Generated binary outputs
are now ignored by Git; reports and compact metrics remain versionable.
For Accessibility, all generated outputs (including JSON/CSV tables and figures)
are ignored; its concise report, code, configs and supplied references are retained.

## SIGReg research strand

Research for Guarantees of Machine Learning, Fall 2026. This strand asks:
**Can LeJEPA's random-slice Gaussian regularizer favor a representation that
suppresses some of the information shared between two views?**

LeJEPA learns a representation by bringing two views of the same object closer
while encouraging the representations to follow a standard Gaussian. Its
SIGReg regularizer checks Gaussianity along random one-dimensional directions.
Here, we study that trade-off in controlled settings where every input factor
is known: paired Gaussian data with linear encoders, and rendered images with
fully trainable nonlinear convolutional encoders.

**Current proposal: [adaptive sampling that preserves the spectral anti-collapse force](SIGReg/PRECISION_SAMPLING.md).**
One failure mechanism and one specified algorithm: random compression can remove
a spectral barrier, while persistent precision sampling targets the full
spectral gradient. Includes a sharp collapse theorem, a coupled learning-dynamics
proof in a controlled model, and an explicit prior-art audit.

**Nonlinear theorem: [selective collapse under the actual SIGReg objective](SIGReg/theory/NONLINEAR_SIGREG_COLLAPSE.md).**
A separate sufficient condition makes every optimum over a broad Lipschitz
encoder class ignore the weaker factors while remaining nonconstant. This
extends factor-removal theory beyond linear encoders, with a different weight
regime and an explicit distinction between intrinsic dimension and covariance rank.

The earlier [nonlinear theory review](SIGReg/THEORY_RESEARCH_DIRECTIONS.md)
is retained as background. Its folding example is a limitation of geometry-only
guarantees, not a failure when the erased feature is an intended nuisance.

**New: [nonlinear images and downstream prediction costs](SIGReg/NONLINEAR_AND_DOWNSTREAM.md).**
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
mean better information retention. The [metric guide](SIGReg/docs/METRICS.md)
defines the units, normalizations, and uncertainty of every reported measure.

The spectral control applies the same one-dimensional statistic along
eigenvectors of the known population covariance. In every main seed pair, the
more suppressed representation scores better under the random-slice objective.
Larger batches and stronger regularization restore substantial factor variance.
See the [empirical report](SIGReg/EMPIRICAL_REPORT.md) for uncertainty, controls,
and optimization gaps.

The original results above concern a **linear Gaussian model**. Participation ratio is not
algebraic rank, and tiny nonzero singular values alone do not prove information
loss under a noiseless inverse. The new controlled-image experiments extend the
empirical evidence; they do not extend the global-minimizer theorem to nonlinear
networks. Natural-image validation and a novelty claim remain open.

## Where to start

| If you want to… | Read |
|---|---|
| Understand the chosen contribution, algorithm, guarantees, and prior art | [Precision sampling proposal](SIGReg/PRECISION_SAMPLING.md) |
| Read the nonlinear SIGReg factor-removal theorem and its conditions | [Nonlinear collapse proof](SIGReg/theory/NONLINEAR_SIGREG_COLLAPSE.md) |
| Read the failure modes in plain language, with proofs in the same file | [Failure modes and proofs](SIGReg/FAILURE_MODES.md) |
| Read the earlier nonlinear counterexamples and their limits | [Nonlinear theory background](SIGReg/THEORY_RESEARCH_DIRECTIONS.md) |
| See nonlinear CNN experiments and measured prediction costs | [New research update](SIGReg/NONLINEAR_AND_DOWNSTREAM.md) |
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
  README.md              Plain-language guide to the local papers
  *.pdf                  Source papers
Accessibility/
  README.md              JEPA accessibility experiment and Slurm instructions
  REPORT.md              Completed pilot conclusions and limitations
  slurm/                 GPU pipeline and CPU checks/report jobs
  results/               Separate learned and constructed experiment evidence
SIGReg/
  README.md              Code map and experiment workflow
  EMPIRICAL_REPORT.md    Main results, generated from saved runs
  NONLINEAR_AND_DOWNSTREAM.md  CNN evidence and downstream prediction costs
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
