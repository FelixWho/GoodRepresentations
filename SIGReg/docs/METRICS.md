# What the reported numbers measure

The original linear experiments report **representation variance, variance
ratios, spectral spread, and custom training objectives**. The alignment component
is a scaled MSE between the two views' representations. The November 2026
[downstream studies](../NONLINEAR_AND_DOWNSTREAM.md) additionally report actual
held-out factor-prediction MSE. These are different quantities.

[Main results](../EMPIRICAL_REPORT.md) · [Model](MODEL.md) ·
[Saved files](../results/README.md)

## Downstream prediction metrics

| Metric | Meaning and reference |
|---|---|
| Shared-factor test MSE | Mean squared prediction error over held-out objects and the named latent-factor group. Lower is better; always predicting zero has expected MSE 1. Exact view coordinates give Bayes MSE 0.4/0.8 for stronger/weaker factors, or 0.4/0.4 in the equal-correlation control. |
| Observed-coordinate test MSE | Error predicting the noisy coordinates rendered into an image. The renderer is invertible, so the ideal reference is 0; predicting zero has expected MSE 1. This is not pixel reconstruction MSE. |
| Population Bayes MSE with representation noise | Analytically optimal shared-factor error for saved linear encoders after specified independent Gaussian noise. It is a robustness scenario, not noise observed during training. |
| Noise standard deviation / representation RMS | Dimensionless noise strength, sometimes plotted as a percentage. Noise is added before any feature preprocessing. |
| Fraction of available shared variance recovered | $(1-\mathrm{MSE})/\rho$ for the named factor group. This measures a specified predictor relative to the original-coordinate reference; it is not mutual information and is not clipped to zero or one. |

Raw probes use one global scale; standardized probes rescale each coordinate;
whitened probes rescale covariance directions. Every transform is fitted only
on the probe-fitting set. Ridge penalties and MLP checkpoints use validation
labels; test labels only measure final error. Fitting-label counts exclude the
separately reported validation labels. Reports state which seed variation or
paired confidence interval each table or figure displays.

The image study's covariance is estimated on thousands of independent images,
not on the small training batch. Full covariance rank does not prove that a
nonlinear encoder retains all input factors. The common-weight objective is
always labeled separately from downstream MSE.

## Read the headline numbers

| Example from the main replication | Metric | How to read it |
|---|---|---|
| 0.00528 | Weaker-factor retained variance, $V_b$ | Average squared encoder gain for a weaker input factor. The input factors have variance 1; an orthogonal encoder gives 1. Small values indicate suppression, not small prediction error. |
| 56.88 | Participation ratio, $P$ | Effective number of covariance directions carrying variance, out of 128. Larger means variance is spread more evenly; it does not measure prediction accuracy. |
| 0.21339 | Expected random-slice objective, $J_{\rm random}$ | Alignment MSE divided by 4, plus a weighted Gaussianity statistic. Lower is better for this particular loss, which can favor suppression. It is not plain MSE or MAE. |

These examples are means over ten trained models, not percentages. Variance
and eigenvalues use squared representation units, relative to unit-variance
input factors. Ratios and fractions are dimensionless. Variances can exceed
1; there is no fixed total-variance constraint. Larger retained variance is
not automatically better, because simply scaling up an encoder increases it.

## Losses: exactly which error is being minimized?

Write the two representations as $Z^{(1)}=WX^{(1)}$ and
$Z^{(2)}=WX^{(2)}$, each with $d$ coordinates. The alignment metric is

$$
A=\frac{1}{4d}\mathbb{E}\left[\|Z^{(1)}-Z^{(2)}\|_2^2\right]
  =\frac14\mathrm{MSE}_{\rm views}.
$$

The MSE averages over objects and representation coordinates. It compares
the two views, not predictions with labels or reconstructions with inputs.
The factor $1/4$ comes from measuring both views' squared distances to
their midpoint. Lower means closer agreement; a constant representation
achieves zero, so alignment alone does not measure representation quality.

The Gaussianity statistic $R$ compares each projected batch's empirical
characteristic function (averages of sine and cosine values) with that of a
standard Gaussian. The implementation uses a weighted sum of squared
differences at 17 frequencies, multiplies by batch size $N$, then averages
over directions and views. It is the **finite-batch Epps–Pulley statistic**,
not MSE on examples, MAE, a probability, or a p-value. Its expected value
need not be zero even for the target Gaussian.

The two full objectives are

$$
J_{\rm random}=A+\beta R_{\rm random},\qquad
J_{\rm spectral}=A+\beta R_{\rm spectral},\qquad
\beta=\frac{\lambda}{1-\lambda}.
$$

Random slicing averages over uniformly random unit directions. The spectral
control averages over eigenvectors of the known population covariance. The
regularizer values are reported **before** multiplication by $\beta$.
All reported $J$ values divide the original weighted LeJEPA loss by
$1-\lambda$. To recover that weighted loss, multiply $J$ by
$1-\lambda$. Use the same evaluated objective, batch size, weight, and
normalization when comparing scores. A random-trained model and a
spectral-trained model can both be evaluated under either objective.

| JSON field / console abbreviation | Definition and scale | Interpretation |
|---|---|---|
| `alignment` | Expected $A$, one quarter of view-to-view MSE; squared representation units | Lower means better view agreement. |
| `random_regularizer`, `spectral_regularizer` | Expected $R$; unweighted, batch-scaled Epps–Pulley statistic units | Lower means a smaller statistic for the indicated projection rule. |
| `random_objective` / `Jrandom`, `spectral_objective` / `Jspectral` | Expected $J=A+\beta R$; custom objective units | Lower is better under that objective, not necessarily better information retention. |
| `train_alignment`, `train_regularizer`, `train_objective` | Same definitions, averaged over the updates since the previous history entry | Training-window averages. With `loss_mode="empirical"`, these use sampled batches; with `"expected"`, they use analytic batch expectations. |
| `objective` in a restricted fit | $J$ for the method being optimized | Same objective units; the fitted encoder is constrained to two group variances. |

The unprefixed history and `final` losses analytically average over the data
batch. Their random-direction expectation is estimated with sampled
evaluation directions; spectral evaluation uses every eigenvalue. Thus
an "expected objective" still has directional Monte Carlo uncertainty.
The exact formula for the finite-batch expectation is in [the model guide](MODEL.md).

## Variance and rank: geometry, not prediction error

Let $W_i$ be column $i$ of the encoder in the latent input basis. There
are $r$ stronger and $d-r$ weaker factors. "Good" and "bad" in saved
keys mean more and less correlated between views, not useful and useless.

$$
V_g=\frac1r\sum_{i\le r}\|W_i\|_2^2,\qquad
V_b=\frac1{d-r}\sum_{i>r}\|W_i\|_2^2.
$$

Each squared column norm is the output variance contributed by a
unit-variance input coordinate. These include that coordinate's shared and
view-specific components; they are not estimates of the shared component
alone. Rotated-input runs map the encoder back to the latent basis first.

Let $s_1\ge\cdots\ge s_d\ge0$ be the eigenvalues of the population
covariance $WW^\top$, not of a minibatch covariance.

| Field / displayed metric | Definition | Range and interpretation |
|---|---|---|
| `variance_good` / `Vg`, `variance_bad` / `Vb` | $V_g,V_b$ above | Nonnegative squared representation units; 0 means annihilation of the group, 1 is the orthogonal-encoder baseline. Tiny nonzero values indicate suppression. |
| `s_good`, `s_bad` | $s_g,s_b$, equal-within-group variances in the restricted family | Same units as $V_g,V_b$, equal to them within that family. These are the sweep heatmap values. |
| `weak_to_good_ratio` / `Vb/Vg` | $V_b/V_g$ | Dimensionless; 1 means equal average variance per factor, near 0 means selective weaker-group suppression. It can exceed 1; undefined if $V_g=0$ (saved as `null`). |
| `weak_trace_fraction` | $(d-r)V_b/[rV_g+(d-r)V_b]$ | Fraction from 0 to 1 of total output variance contributed by weaker input factors. Balanced per-factor retention gives $(d-r)/d$, not generally 1/2. |
| `eigenvalues` | $s_1,\ldots,s_d$ in descending order | Squared representation units. Plot x-axis is an index, not an eigenvalue. A flat spectrum indicates even spread; 1 is the standard-Gaussian target variance. |
| `effective_rank` / legacy `rank`, `effrank` | Participation ratio $P=(\sum_i s_i)^2/\sum_i s_i^2$ | From 1 to $d$ for a nonzero encoder; code returns 0 for a zero encoder. Larger means more evenly spread variance. **Not algebraic rank or entropy-based RankMe.** |
| `relative_eigenvalue_ranks` / summary `ranks` | Number of eigenvalues with $s_i>\tau s_1$, for each saved threshold $\tau$ | Integer count from 0 to $d$; depends on the stated relative threshold. |
| `tail_trace_fraction` | $\sum_{i=r+1}^d s_i/\sum_{i=1}^d s_i$ | Fraction of variance in the smallest $d-r$ eigenvalues; 0 indicates an absent spectral tail, and a flat spectrum gives $(d-r)/d$. Added by the campaign analyzer. |

The spectral tail and weaker input group need not be the same subspace.
Variance ratios and participation ratio describe different aspects of
collapse. Neither small nonzero variance nor a low participation ratio
alone proves that information cannot be recovered by an exact noiseless
inverse. The theorem's exact-rank statement is a separate result.
Here "0 means annihilation" refers to mathematical zero. Recorded variances
can round or underflow to zero even when weights are nonzero; the float64
benchmark diagnostics report scale-stable log variances for that reason.

## What error bars, ± signs, and intervals mean

| Where it appears | What varies | Meaning |
|---|---|---|
| Main and initial-result tables: mean ± SD | Training seed | Arithmetic mean and sample standard deviation across trained models. SD describes run-to-run variability, not MAE or a confidence interval. |
| Campaign plots: dots/bars and whiskers/shading | Training seed | Replication dots are individual seeds; short lines/bars are means. Spectrum lines are pointwise medians, shading is min–max. Robustness/control dots are means, whiskers are min–max, not SD or 95% intervals. |
| Summary `ci95` | Training seed | 95% Student-t interval for the mean, using sample SD divided by the square root of seed count. `n` inside a metric summary is seed count, not batch size. |
| `random_objective_se` / CLI `Jrandom +/- ...` | Evaluation directions for one fixed encoder | One Monte Carlo standard error, in $J$ units. It excludes variation across trained models. |
| Initial `summary.json`: `*_mean`, `*_sd` | Training seed | Mean and sample SD of the named field. In particular, `random_objective_se_mean` averages evaluation SEs; it is not the SE of a pooled result. |
| Held-out `empirical_se` and paired-difference `se` | Independent fresh minibatches | SE of the mean objective or paired objective difference over those batches, including sampled directions. |
| Held-out `analytic_se` | Evaluation directions | Directional SE of analytic-batch evaluation; zero for the spectral objective. |
| Benchmark `paired_standard_error`, `ci95` | Common evaluation directions | SE of trained-minus-restricted $J_{\rm random}$; interval is estimate ± 1.96 SE. This is distinct from the seed-based t intervals. |

With only one seed, stored seed SD is 0 and the campaign's seed confidence
interval is `null`; that does not establish reproducibility. A log axis
changes how values are displayed, not which metric is plotted. The initial
spectrum plots clip values below $10^{-16}$ to that display floor.

## Differences, validation, and numerical diagnostics

| Field or reported number | Meaning / units |
|---|---|
| `random_objective_random_minus_spectral`, `spectral_objective_random_minus_spectral` | Paired difference between random-trained and spectral-trained models, evaluated under the named $J$. Negative favors the random-trained model under that objective. |
| Held-out `empirical_mean`, `analytic_mean` | Mean full $J$ for the specified `trained` and `evaluated` methods; not plain MSE. |
| Held-out `paired_random_objective_difference` | Random-trained minus spectral-trained $J_{\rm random}$, using shared fresh batches. Negative favors the random-trained model. |
| `difference_in_combined_standard_errors` | Signed empirical-minus-analytic objective difference divided by the square root of the sum of their squared SEs. Dimensionless validation discrepancy; closer to 0 means better agreement. |
| `observed_correlations`, `observed_correlation_se` | Mean cross-view products for stronger and weaker input groups, and their batch-based SEs. Because population means are 0 and variances are 1, these estimate the model correlations; they are not finite-sample Pearson coefficients. |
| Benchmark `paired_objective_difference` / `ΔJ` | Trained $J_{\rm random}$ minus restricted-benchmark $J_{\rm random}$. Positive means the trained model scores worse. A feasible witness comparison, not a global optimality gap certificate. |
| Benchmark `estimated_objective` | Restricted benchmark objective plus the paired difference; $J_{\rm random}$ units. |
| `log10_weak_group_variance` | Base-10 logarithm of $V_b$, evaluated without directly squaring tiny weights. For example, −400 means variance $10^{-400}$, not a negative variance. `null` means the whole weaker block is zero. |
| `weak_maximum_absolute_weight`, `weak_nonzero_entries` | Largest absolute encoder coefficient and count of nonzero coefficients in the weaker block. The maximum is not MAE. |
| `quadrature_difference`, `quadrature_48_96_objective_difference` | Absolute difference between two quadrature evaluations/solutions, in $J$ units. Smaller indicates numerical agreement, not better prediction. |
| `kkt_residual` | Maximum absolute projected first derivative of the restricted objective; objective units per variance unit. Near 0 indicates first-order stationarity, not global optimality. |
| `gradient`, `bad_variance_derivative` | Derivatives of the restricted $J$ with respect to $s_g,s_b$, or just $s_b$; objective units per variance unit. |

The parameter-sweep CSVs use `objective` for the method named in that row.
Their `collapse_certified` and `spectral_full_rank_certified` fields are
Boolean theorem checks, not measured accuracies or probabilities.

`audit.json` additionally stores mathematical constants defined in
[the theory guide](THEORY.md): `Q4`, `B0`, `H`, `K`, `threshold`, `d_plus_2`,
`spectral_zero_slope`, `Gprime_at_one`, and `half_rank_coefficient`.
`regularizer_only_isotropic_variance` is a fitted variance;
`continuous_baseline` is the whole-line statistic at unit variance;
`continuous_half_rank_coefficient` is the corresponding expansion constant.
`critical_N_over_d` is an asymptotic batch/dimension ratio, and
`limiting_s_good`, `limiting_s_bad` are predicted variances. These are
analytic quantities, not dataset performance scores.

Configuration values such as dimension, batch size, learning rate, step
count, seed, and evaluation direction count are not quality metrics.
`seconds` is per-run elapsed training/evaluation time in seconds;
`total_training_seconds` sums it over runs, even when they ran in parallel.
The raw keys remain stable for compatibility; this guide also decodes the
abbreviations printed by the original trainer.
