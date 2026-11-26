# Experiment A — Reusable interaction learning: 24-world confirmation

**Complete: 24/24 independent confirmation worlds, each with a paired negative control (48 cases). No missing methods or declared method failures. Both shared heads pass the prespecified primary criterion.**

Learning shared scalar functions from observation targets produces much better prediction of previously absent pair interactions than the prespecified fixed tanh head, provided the primitive coordinates are supplied and functions are shared across pairs. Removing function sharing reverses the average advantage. This establishes a conditional empirical mechanism result; Experiment A alone makes no claim about learned JEPA representations.

[Prespecified protocol](../protocols/REUSE_CONFIRMATION_PROTOCOL.md) · [Frozen configuration](../../results/reuse_confirmation_v1/config.json) · [Per-world results](../../results/reuse_confirmation_v1/confirmation/oracle_analysis/summary.json) · [Analysis script](../../results/reuse_confirmation_v1/confirmation/oracle_analysis/analyze.py) · [Raw cases](../../results/reuse_confirmation_v1/confirmation/oracle).

## Primary result

MSE is evaluated against noiseless test targets. The primary budget is **128 training plus 128 validation labels per downstream task**, not 128 total. Five paired training-label noise draws (variance 0.1) and five absent pairs are averaged within each world; the 24 worlds, seeds 2000–2023, are the independent statistical units. Smoke seeds are excluded.

The primary contrast is learned minus fixed tanh, so negative is better. These paired Student-t intervals are individually 97.5%, giving at least 95% simultaneous coverage for the two prespecified contrasts. Success requires an upper endpoint below zero and a mean reduction of at least 0.02.

| Head | Paired MSE difference [simultaneous interval] | Worlds improved | Criterion |
|---|---|---|---|
| shared_moments | -0.1620 [-0.2417, -0.0823] | 24/24 | Pass |
| shared_prediction | -0.1590 [-0.2387, -0.0792] | 24/24 | Pass |

Both heads win in every world. Relative to fixed tanh, the reduction in the mean MSE is **93.8% for shared moments** and **92.1% for the shared neural head**. This percentage is a ratio of world means, not an average of within-world percentages.

| Method | Observed-pair MSE [95% CI] | Absent-pair MSE [95% CI] | Absent-pair MSE, 16,384 noiseless labels |
|---|---|---|---|
| shared_moments | 0.0104 [0.0098, 0.0110] | 0.0106 [0.0101, 0.0111] | 0.001012 |
| shared_prediction | 0.0133 [0.0118, 0.0149] | 0.0136 [0.0120, 0.0152] | 0.003741 |
| fixed_tanh10 | 0.1819 [0.1028, 0.2611] | 0.1726 [0.1035, 0.2417] | 0.151841 |
| raw_pairs10 | 0.3962 [0.3372, 0.4552] | 0.3943 [0.3408, 0.4478] | 0.347150 |
| fixed_selected10 | 0.0120 [0.0113, 0.0128] | 1.0127 [1.0083, 1.0172] | 0.985215 |
| pair_prediction | 0.1096 [0.0786, 0.1406] | 1.0175 [1.0130, 1.0220] | 1.000121 |
| generic_prediction | 0.2017 [0.1501, 0.2533] | 1.0169 [1.0127, 1.0210] | 0.997849 |
| full_dictionary | 1.0829 [0.9866, 1.1792] | 1.1183 [1.0023, 1.2342] | 0.000564 |

All compact methods expose ten features with effective rank ten, common reference-split covariance normalization, and a downstream coefficient-norm cap of two. The full dictionary exposes 570 features and is a capacity reference. Shared moments learns 20 coefficients in a fixed four-tanh endpoint bank; it is not a freely learned neural function family. The neural head learns nonlinear scalar functions, one per coordinate, and reuses them across pairs.

## Label efficiency

These are mean absent-pair MSEs. Each training-label count also receives an equal validation-label count. The separate 16,384-label diagnostic above is noiseless and should not be interpreted as another point on the noisy-label learning curve.

| Training labels | Shared moments | Shared neural | Fixed tanh | Full dictionary |
|---|---|---|---|---|
| 16 | 0.1979 | 0.2049 | 0.4064 | 1.1102 |
| 32 | 0.0538 | 0.0588 | 0.2441 | 1.0997 |
| 64 | 0.0220 | 0.0252 | 0.1937 | 1.1334 |
| 128 | 0.0106 | 0.0136 | 0.1726 | 1.1183 |
| 512 | 0.0033 | 0.0061 | 0.1572 | 0.7710 |

Both shared heads with 32 training + 32 validation labels outperform fixed tanh with 512 + 512 labels. This is a comparison at the tested budgets, not an estimate of an exact sample-complexity ratio.

![Label efficiency with world-level 95% intervals](../../results/reuse_confirmation_v1/confirmation/oracle_analysis/label_efficiency.png)

## Negative control: functions differ between pairs

Independent endpoint functions are assigned to each pair. The functions for absent pairs never enter observations, so the shared-function identification argument no longer applies. The numerical comparison below is paired across the same 24 seeds. These are descriptive 95% intervals, without multiplicity adjustment.

| Method | Shared-world absent MSE | Negative-control absent MSE | Negative control minus fixed tanh [95% CI] |
|---|---|---|---|
| shared_moments | 0.0106 | 0.2812 [0.2092, 0.3531] | 0.0836 [0.0267, 0.1405] |
| shared_prediction | 0.0136 | 0.2653 [0.1891, 0.3416] | 0.0677 [0.0156, 0.1199] |
| fixed_tanh10 | 0.1726 | 0.1976 [0.1404, 0.2548] | Reference |

The learned methods become worse than fixed tanh on average, with both paired intervals above zero; each beats tanh in only 7/24 control worlds. Their error increases in every paired world compared with the shared condition. The remaining predictive ability is compatible with similarity within the sampled function families and downstream labels; the negative control is not expected to force every predictor to unit error.

## Robustness and what the baselines tell us

There are six worlds per function family. Both learned heads beat fixed tanh in all six worlds of each family. Family-level intervals are descriptive and imprecise; the erf intervals cross zero even though all six differences favor learning. The pooled 24-world comparison is the prespecified test.

| Family | Shared moments MSE | Shared neural MSE | Fixed tanh MSE | Moments minus tanh [95% CI] | Neural minus tanh [95% CI] |
|---|---|---|---|---|---|
| tanh | 0.0110 | 0.0156 | 0.1859 | -0.1749 [-0.3167, -0.0332] | -0.1704 [-0.3118, -0.0289] |
| erf | 0.0110 | 0.0118 | 0.2322 | -0.2212 [-0.5104, 0.0680] | -0.2204 [-0.5094, 0.0686] |
| rational | 0.0103 | 0.0142 | 0.1594 | -0.1490 [-0.2713, -0.0268] | -0.1452 [-0.2686, -0.0218] |
| mixed | 0.0101 | 0.0130 | 0.1129 | -0.1028 [-0.1794, -0.0261] | -0.0999 [-0.1761, -0.0236] |

The fixed tanh primary comparator is also the best fixed compact candidate by aggregate absent-pair MSE in these results. That agreement does not change the prespecified comparison.

The observation-selected baseline chooses `fixed_tanh_compressed10` in all 24 shared and all 24 control worlds. It predicts observed pairs well (shared-world MSE 0.0120) but absent pairs poorly (1.0127). Observation-prediction-based selection therefore does not ensure absent-mechanism accessibility. Its large deficit is not the main evidence for success: the harder fixed tanh comparison is the primary result.

Non-shared pair and generic heads also have absent-pair errors near one. Their failures are outcomes under the tested architecture and optimization budget, not proofs that such models can never generalize.

The full fixed dictionary reaches MSE 0.000564 in the separate large-label noiseless diagnostic, better than either compact learned head. Thus the fixed dictionary contains sufficient approximation capacity. The demonstrated benefit is compact accessibility and label efficiency under the specified readout, not unique information preservation or the inability of fixed features to express these targets. Large dictionaries may behave differently with other downstream estimators; those were not tested.

## Training cost and capacity

Times are mean recorded head-fit times per shared world on the allocated hardware. They exclude downstream evaluation and the later common observation-decoder fit. Fixed methods with zero recorded fit time still require feature construction and normalization. This is not an equal-compute comparison.

| Method | Exposed width / mean rank | Recorded fitted parameters | Mean fit seconds |
|---|---|---|---|
| shared_moments | 10 / 10.0 | 20 | 0.072 |
| shared_prediction | 10 / 10.0 | 1941 | 9.931 |
| fixed_tanh10 | 10 / 10.0 | 0 | 0.000 |
| fixed_selected10 | 10 / 10.0 | 1600 | 0.662 |
| pair_prediction | 10 / 10.0 | 2346 | 7.599 |
| generic_prediction | 10 / 10.0 | 2218 | 5.373 |
| full_dictionary | 570 / 549.0 | 0 | 0.000 |

Parameter accounting differs by method: shared moments records its 20 scalar coefficients; the neural totals include their training decoder (shared: 245 feature parameters, 1,941 total; pair: 650 and 2,346; generic: 522 and 2,218). Fixed-selected records the chosen 1,600-coefficient projection, while its timing sums candidate fitting. Fixed dictionaries have no learned shape parameters. Normalization estimates and downstream readout coefficients are excluded from these counts.

## Scope and verification

- Oracle primitive coordinates and known factor count five are supplied. Head fitting receives observation targets, but no interaction targets, true scalar functions, or graph labels. This is not fully unsupervised discovery of primitives.
- All worlds use independent Gaussian primitives, odd scalar-function families, a five-cycle of observed pairs, a favorable additive cubic core, and dense linear observation mixing. Each factor participates in observed interactions. The result is conditional on this structured world family.
- Held-out pairs are absent from observation generation, not held-out regions of latent-value support. Downstream probes do receive labels for the absent-pair targets after heads freeze; this is label-efficient transfer rather than zero-shot prediction.
- A checks the reuse mechanism, not a JEPA-specific advantage, an objective guarantee at its optimum, or a general-purpose compositional representation. Experiment B addresses learned coordinates separately.
- Rechecked all 24 completion markers, non-quick manifests, all 48 cases, saved head-state/frozen-result hashes, array finiteness, compact widths, and the observation-only fixed-selection rule. No outcomes were excluded. The source snapshot and raw arrays were not modified.

## Complete fixed-feature and control results

All intervals below are descriptive 95% Student-t intervals across worlds. Individual candidates are reported for transparency; they are not additional prespecified primary tests.

| Method | Shared-world observed MSE | Shared-world absent MSE [95% CI] | Control absent MSE [95% CI] |
|---|---|---|---|
| fixed_hermite_component0 | 0.3963 | 0.3945 [0.3409, 0.4481] | 0.4265 [0.3829, 0.4701] |
| fixed_hermite_component1 | 1.0189 | 1.0161 [1.0123, 1.0200] | 1.0132 [1.0080, 1.0185] |
| fixed_hermite_component2 | 1.0674 | 1.0389 [1.0206, 1.0572] | 1.0544 [1.0243, 1.0846] |
| fixed_hermite_compressed10 | 0.2421 | 1.0147 [1.0054, 1.0239] | 1.0099 [1.0024, 1.0173] |
| fixed_random_component0 | 0.3759 | 0.3723 [0.3025, 0.4421] | 0.4066 [0.3441, 0.4690] |
| fixed_random_component1 | 0.4374 | 0.4329 [0.3703, 0.4955] | 0.4455 [0.3717, 0.5194] |
| fixed_random_component2 | 0.4716 | 0.4589 [0.3918, 0.5260] | 0.4925 [0.4358, 0.5491] |
| fixed_random_component3 | 0.3931 | 0.3927 [0.3316, 0.4538] | 0.4012 [0.3531, 0.4492] |
| fixed_random_compressed10 | 0.0627 | 1.0086 [1.0049, 1.0123] | 1.0054 [1.0006, 1.0101] |
| fixed_selected10 | 0.0120 | 1.0127 [1.0083, 1.0172] | 1.0089 [1.0055, 1.0122] |
| fixed_spline_component0 | 1.1127 | 1.1404 [1.0207, 1.2601] | 1.1926 [1.0299, 1.3554] |
| fixed_spline_component1 | 0.9204 | 0.9212 [0.9084, 0.9341] | 0.9269 [0.9159, 0.9379] |
| fixed_spline_component2 | 0.9469 | 0.9459 [0.9313, 0.9606] | 0.9351 [0.9219, 0.9482] |
| fixed_spline_component3 | 1.0116 | 1.0119 [1.0083, 1.0156] | 1.0099 [1.0068, 1.0131] |
| fixed_spline_compressed10 | 0.1399 | 1.0108 [1.0063, 1.0153] | 1.0073 [1.0032, 1.0115] |
| fixed_tanh10 | 0.1819 | 0.1726 [0.1035, 0.2417] | 0.1976 [0.1404, 0.2548] |
| fixed_tanh_component0 | 0.2909 | 0.2838 [0.2253, 0.3424] | 0.3181 [0.2685, 0.3676] |
| fixed_tanh_component1 | 0.2057 | 0.1956 [0.1325, 0.2586] | 0.2306 [0.1757, 0.2855] |
| fixed_tanh_component2 | 0.1819 | 0.1726 [0.1035, 0.2417] | 0.1976 [0.1404, 0.2548] |
| fixed_tanh_component3 | 0.2347 | 0.2257 [0.1550, 0.2964] | 0.2391 [0.1830, 0.2952] |
| fixed_tanh_compressed10 | 0.0120 | 1.0127 [1.0083, 1.0172] | 1.0089 [1.0055, 1.0122] |
| full_dictionary | 1.0829 | 1.1183 [1.0023, 1.2342] | 1.0926 [0.9814, 1.2038] |
| generic_prediction | 0.2017 | 1.0169 [1.0127, 1.0210] | 1.0126 [1.0087, 1.0164] |
| pair_prediction | 0.1096 | 1.0175 [1.0130, 1.0220] | 1.0135 [1.0096, 1.0175] |
| raw_pairs10 | 0.3962 | 0.3943 [0.3408, 0.4478] | 0.4265 [0.3830, 0.4701] |
| shared_moments | 0.0104 | 0.0106 [0.0101, 0.0111] | 0.2812 [0.2092, 0.3531] |
| shared_prediction | 0.0133 | 0.0136 [0.0120, 0.0152] | 0.2653 [0.1891, 0.3416] |
