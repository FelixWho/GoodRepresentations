# Historical results and provenance

Raw results are local and gitignored. Selected reference evidence is retained in
[evidence/](evidence/); report regeneration requires the local run artifacts.

This directory contains the evidence behind the [empirical report](../EMPIRICAL_REPORT.md),
[nonlinear/downstream update](NONLINEAR_AND_DOWNSTREAM.md), and
[theory guide](THEORY.md). The original linear result is the 131-run
campaign plus nine follow-ups. Earlier exploratory runs and restricted numerical
benchmarks are retained separately. No result selection is applied to campaign
summaries.

**Identify a number first:** the [metric guide](METRICS.md) defines
every loss, variance, ratio, rank statistic, CSV/JSON field, and uncertainty
convention. In the original training metrics, only alignment is a scaled MSE;
the full loss includes a Gaussianity statistic. The new downstream studies also
report actual held-out factor-prediction MSE, explicitly labeled as such.

## Which outputs to read

| Path | Contents | Role |
|---|---|---|
| [linear_downstream_20261101/REPORT.md](../results/linear_downstream_20261101/REPORT.md) | Linear checkpoint prediction errors, whitening controls, and noise sensitivity | Downstream evaluation without retraining |
| [nonlinear_images_20261101/REPORT.md](../results/nonlinear_images_20261101/REPORT.md) | Controlled CNN experiments, all planned runs, per-factor probes, and figures | Nonlinear image evidence |
| [nonlinear_images_20261101/large_probe_followup/REPORT.md](../results/nonlinear_images_20261101/large_probe_followup/REPORT.md) | More fitting labels and larger nonlinear decoders on frozen CNNs | Exploratory probe-capacity check |
| [nonlinear_images_20261101/large_probe_followup/EXTENSION_REPORT.md](../results/nonlinear_images_20261101/large_probe_followup/EXTENSION_REPORT.md) | Larger probes before and after uniform-slice continuation from supervised CNNs | Warm-start decoding cost |
| [nonlinear_images_20261101/large_probe_followup/TRANSFER_REPORT.md](../results/nonlinear_images_20261101/large_probe_followup/TRANSFER_REPORT.md) | Recover shared factors via an observed-coordinate decoder | Privileged-label recoverability diagnostic |
| [empirical_campaign/summary.json](../results/empirical_campaign/summary.json) | Completion counts, per-group metrics, seed variation, paired comparisons | Main 131-run campaign |
| [empirical_campaign/runs.csv](../results/empirical_campaign/runs.csv) | One row per trained model | Flat table for further analysis |
| [empirical_followups/summary.json](../results/empirical_followups/summary.json) | Nine additional runs | Batch size exceeding dimension and longer training at dimension 512 |
| [empirical_followups/runs.csv](../results/empirical_followups/runs.csv) | One row per follow-up | Flat follow-up table |
| [empirical_campaign/heldout_anchor_seed0.json](../results/empirical_campaign/heldout_anchor_seed0.json) | Independent empirical loss validation on 2,048 fresh minibatches | Checks the analytic evaluator against actual sampled data |
| [empirical_campaign/paired_benchmarks.json](../results/empirical_campaign/paired_benchmarks.json) | Precise restricted-witness comparison and underflow diagnostics | Convergence check for three float64 models |
| [audit.json](../results/audit.json) | Theorem constants, restricted optima, asymptotic convergence | Deterministic mathematical checks |
| [sweep.csv](../results/sweep.csv), [sensitivity.csv](../results/sensitivity.csv) | 378 and 72 two-variance fits | Restricted parameter sweeps |
| [empirical_d128_n32/summary.json](../results/empirical_d128_n32/summary.json) | Six earlier empirical runs, 3,000 steps each | Historical exploration; not part of the 140-run campaign |
| [expected_d128/summary.json](../results/expected_d128/summary.json) | Four earlier analytic-batch runs | Historical exploration; not part of the 140-run campaign |
| `local/` | New smoke runs and personal experiments | Ignored by Git; not part of the reference evidence |

The [initial experiment notes](INITIAL_EXPERIMENTS.md) record the older
settings. Their learning rates and training durations differ from the main
campaign, so their residual variance is not a like-for-like seed comparison.

## Main campaign groups

Each seed normally trains a random-slice encoder and a spectral encoder with
the same initialization and sampled-view stream. The fresh-direction ablations
train only the random method. Unless varied by the group, settings are
$d=128,r=64,N=32,\rho_g=.6,\rho_b=.2,\lambda=.05$, with 64 directions per
update and 8,000 Adam steps. Exact settings are in [plan.json](../results/empirical_campaign/plan.json).

| Group identifiers | Runs | Question |
|---|---:|---|
| `anchor` | 20 | Ten paired seeds, 12,000 steps: does the main result repeat? |
| `dimension_32`, `dimension_64`, `dimension_256`, `dimension_512` | 24 | Does suppression persist as dimension changes at fixed batch size? |
| `ratio_d64`, `ratio_d256` | 12 | What happens at fixed batch-to-dimension ratio? |
| `certified_n8` | 6 | What happens where both theorem certificates hold? |
| `batch_512`, `batch_1024` | 12 | Do larger batches restore factor variance? |
| `strong_weight` | 6 | Does stronger regularization restore factor variance? |
| `equal_correlations` | 6 | Does factor-group preference disappear without a correlation gap? |
| `rotated_input` | 6 | Does the effect survive a dense input rotation? |
| `gaussian_init` | 6 | Does it survive a different initialization? |
| `spectral_warm_start` | 6 | Does training leave an already full-rank spectral optimum? |
| `slices_16`, `slices_256`, `slices_1024` | 9 | Is suppression sensitive to the number of fresh directions? |
| `sgd` | 6 | Does it survive momentum SGD? |
| `expected_double` | 6 | Does it persist with analytic batch expectations and float64? |
| `long_training` | 6 | What remains after 48,000 steps? |

The [follow-up plan](../results/empirical_followups/plan.json) adds six
`batch_exceeds_dimension` runs at $d=32,N=64$ and three
`dimension_512_refined` random-only runs with more steps and a lower learning
rate. These were chosen after the main campaign to investigate specific
questions, not to enlarge an independent seed sample.

## Campaign file format

A training run has a shared basename such as `anchor_random_seed0`:

- `<run>.json` stores the configuration, method, seed, elapsed training time,
  final metrics, learning history, theorem certificates, and core source hashes.
- `<run>.npz` stores the encoder matrix in the NumPy array `W`. Campaign
  checkpoints use latent input coordinates, including after rotated-input
  training; `checkpoint_basis` records that convention.
- `plan.json` stores every planned configuration, Python and package versions,
  and SHA-256 hashes of `objective.py` and `sigreg_full_matrix.py`.
- `summary.json` and `runs.csv` are derived by `analyze_campaign.py`.
- `last_execution.json` records the most recent invocation's selected runs or
  failures. It is not the campaign completion record; use the plan and summary.

The main plan was saved before training. Resume checks compatibility and refuses
to reuse a checkpoint from a different configuration or core implementation.
The historical campaign recorded 140 models. Some large artifacts were removed in the
November 21 cleanup; inspect local availability before attempting saved-run replay.
Training versions are stored at plan level, not repeated in every run record.

An individual run launched through `sigreg_full_matrix.py` instead uses
`manifest.json`, lists its run filenames and benchmarks, and has no campaign
`job` field or source-hash guard. Use `plot_results.py` for that format.

## Metrics inside a run

The `final` object and entries of `history` share the population metrics.
Histories additionally include step number, learning rate, and window-averaged
training losses; the full eigenvalue vector is saved only in `final`.

| Field | Metric and scale |
|---|---|
| `variance_good`, `variance_bad` | Per-factor retained variances $V_g,V_b$, squared representation units; orthogonal baseline 1; near 0 means suppression |
| `weak_to_good_ratio` | $V_b/V_g$, dimensionless; 1 means equal per-factor retention, near 0 means selective suppression |
| `weak_trace_fraction` | Fraction of total variance contributed by weaker input factors, from 0 to 1 |
| `effective_rank` | Participation ratio, effective direction count from 1 to $d$ for a nonzero encoder; not exact rank |
| `eigenvalues` | Descending population covariance variances, squared representation units |
| `relative_eigenvalue_ranks` | Count above each saved threshold times the largest eigenvalue |
| `alignment` | Expected view-to-view MSE/4, squared representation units |
| `random_regularizer`, `spectral_regularizer` | Expected unweighted, batch-scaled Epps–Pulley statistic $R$; lower is better for that statistic |
| `random_objective`, `spectral_objective` | Full expected $J=\mathrm{MSE}_{\rm views}/4+\beta R$; custom objective units, lower is better |
| `random_objective_se` | Directional Monte Carlo standard error, in the same $J$ units |
| `train_alignment`, `train_regularizer`, `train_objective` | Same loss scales, averaged over updates since the previous log entry |
| `tail_trace_fraction` | Fraction of total variance in the bottom $d-r$ eigenvalues; added by the analyzer |

Here $\beta=\lambda/(1-\lambda)$. The [full field dictionary](METRICS.md)
also covers restricted sweep/audit values, paired objective differences,
held-out comparisons, numerical residuals, and base-10 log variances.
Raw field names are stable; `effective_rank` and legacy console `rank` mean
participation ratio throughout the Python results.

Weak-group variance and spectral tail variance are different quantities: one
refers to input factors and the other to output covariance eigenvalues.
Seed standard deviations and confidence intervals in `summary.json` describe
variation across training seeds, separately from directional evaluation error.

In float64 analytic-batch runs, extremely small nonzero weights can square to
zero through underflow. `paired_benchmarks.json` includes scale-stable log
variances and nonzero-entry counts. A printed zero is not proof of exact
mathematical rank loss.

## Figures and regeneration

The main campaign contains `replication`, `robustness`, and `controls` figures
in PNG and PDF formats. Earlier trainer runs contain `diagnostics_n*.png/pdf`.
The restricted sweep figure is `sweep_a0.5_g0.6_b0.2.png/pdf`.

| Figure | What each panel or color measures |
|---|---|
| `replication` | Per-factor variance (dots: seeds, lines: means); covariance eigenvalues (median and min–max); full objective $J$ (bars: seed means, dots: seeds) |
| `robustness` | Weaker/stronger per-factor variance ratio, logarithmic x-axis; dots: seed means, whiskers: min–max |
| `controls` | The same dimensionless variance ratio on a linear y-axis; dots: means, whiskers: min–max |
| `diagnostics_n*` | Own-method $J$, alignment MSE/4, unweighted $R$, participation ratio, group variances, covariance eigenvalues; each curve is a seed |
| `sweep_a*` | Heatmap color: restricted weaker-factor variance $s_b$ in squared representation units; white crosses: theorem certificate |

The plot axes and colorbars carry metric names and units. Plot legends name
the **training** method; an objective axis names the **evaluation** method.

Run `make report` from the repository root to regenerate the main figures,
summaries, and report. It reads the saved runs and does not launch training.
The [reproduction guide](REPRODUCING.md) covers independent validation,
fresh training, and how to generate a report for a separate output directory.
