# Synthetic Factor Recovery with Diffusion

**Experiment 1 · GoodRepresentations · 30 November 2026**

**Binary factors.** Adding coupled diffusion to vertex hypercube raised mean single-coordinate accuracy from **96.25% to 97.50%**. Seed 3 went from 93.75% to 100%. The other four seeds tied, including three already at 100%. The positive mean is a one-seed result.

**Continuous factors.** Vertex hypercube already recovered the factors well. Its mean single-coordinate test R² changed from **0.96987 to 0.96949** with diffusion. Continuous hypercube went from **0.96843 to 0.95710**, with lower scores on all five seeds. Its matched response selectivity also fell on all five seeds, from 0.92770 to 0.85095 on average. Its full linear probe stayed near 0.9705, so the full embedding retained linearly accessible factor information even as it became harder to read individual factors from their assigned coordinates.

**Alignment.** Diffusion slightly lowered mean squared view-to-view distance in each comparison. It lowered the distance on 3/5 binary vertex seeds, 4/5 continuous vertex seeds, and 4/5 continuous-hypercube seeds. The last comparison illustrates that better mean alignment can accompany poorer coordinate recovery.

The evidence comprises five paired seeds per method and domain, with 15 newly trained diffusion models and 25 archived baselines. Binary factors have three methods and continuous factors have five. Every planned run has saved measurements and a checkpoint. The binary tests use fresh noise on all 16 training configurations. This experiment addresses factor accessibility and specialization on these generators. Generalization to unseen compositions requires a separate experiment.

## All methods

Entries are seed mean ± sample standard deviation (five seeds). Binary probe scores are percentages. Continuous probe scores are test R². Selectivity is a fraction on a 0–1 scale. Lower alignment is better. The seed-to-seed SD describes variability across runs.

### Binary factors

| Method | One coordinate | Full linear | Quadratic | Selectivity | Alignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 · Full SIGReg | 88.69 ± 7.64 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.4934 ± 0.0765 | 0.0593 ± 0.0019 |
| M1 · Vertex hypercube | 96.25 ± 5.59 | 98.62 ± 2.74 | 99.11 ± 1.81 | 0.8780 ± 0.1074 | 0.0673 ± 0.0059 |
| M3 · Vertex + diffusion | 97.50 ± 5.59 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.9113 ± 0.1028 | 0.0666 ± 0.0054 |

### Continuous factors

| Method | One coordinate | Full linear | Quadratic | Selectivity | Alignment | Scaled alignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 · Full SIGReg | 0.6326 ± 0.1167 | 0.9707 ± 0.0006 | 0.9710 ± 0.0006 | 0.4966 ± 0.0809 | 0.1890 ± 0.0038 | 0.1890 ± 0.0038 |
| M1 · Vertex hypercube | 0.9699 ± 0.0011 | 0.9709 ± 0.0006 | 0.9713 ± 0.0006 | 0.9484 ± 0.0114 | 0.1463 ± 0.0024 | 0.1463 ± 0.0024 |
| M2 · Continuous hypercube | 0.9684 ± 0.0010 | 0.9705 ± 0.0005 | 0.9710 ± 0.0006 | 0.9277 ± 0.0087 | 0.0584 ± 0.0012 | 0.1753 ± 0.0035 |
| M3 · Vertex + diffusion | 0.9695 ± 0.0010 | 0.9709 ± 0.0006 | 0.9712 ± 0.0005 | 0.9445 ± 0.0098 | 0.1461 ± 0.0030 | 0.1461 ± 0.0030 |
| M4 · Continuous + diffusion | 0.9571 ± 0.0013 | 0.9705 ± 0.0007 | 0.9709 ± 0.0005 | 0.8509 ± 0.0035 | 0.0577 ± 0.0017 | 0.1731 ± 0.0052 |

Full SIGReg attained 100% on both full-embedding binary probes despite relatively weak single-coordinate recovery. For continuous factors, the five full linear scores cluster around 0.971 while their single-coordinate scores span 0.633–0.970.

![Single-coordinate versus full linear recovery across methods](../results/coupled/experiment1/figures/recovery.png)

Each point is a seed. Short horizontal bars give the five-seed means. The binary and continuous panels use different outcome units.

## Per-seed comparisons

The first two tables give the absolute single-coordinate scores for every run. The third gives the effect of adding diffusion to its own base objective. Full-precision results for the other probes and alignment are in the [per-seed measurements](../results/coupled/experiment1/tables/per_seed.csv) and [all paired method differences](../results/coupled/experiment1/tables/all_pairwise_deltas.csv).

### Binary accuracy (%)

| Seed | M0 · Full SIGReg | M1 · Vertex hypercube | M3 · Vertex + diffusion |
| --- | ---: | ---: | ---: |
| 0 | 83.91 | 100.00 | 100.00 |
| 1 | 98.44 | 87.50 | 87.50 |
| 2 | 90.65 | 100.00 | 100.00 |
| 3 | 78.59 | 93.75 | 100.00 |
| 4 | 91.85 | 100.00 | 100.00 |

### Continuous test R²

| Seed | M0 · Full SIGReg | M1 · Vertex hypercube | M2 · Continuous hypercube | M3 · Vertex + diffusion | M4 · Continuous + diffusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.56080 | 0.97024 | 0.96895 | 0.97003 | 0.95564 |
| 1 | 0.72602 | 0.96815 | 0.96766 | 0.96769 | 0.95649 |
| 2 | 0.58999 | 0.97107 | 0.96993 | 0.97006 | 0.95907 |
| 3 | 0.50420 | 0.97007 | 0.96790 | 0.96957 | 0.95740 |
| 4 | 0.78197 | 0.96981 | 0.96772 | 0.97010 | 0.95691 |

### Diffusion minus the matched baseline

Binary recovery differences are percentage points. Continuous recovery differences are R². Selectivity and native alignment differences use their original units. Positive recovery or selectivity and negative alignment indicate improvement.

| Comparison | Seed | Δ recovery | Δ selectivity | Δ alignment |
| --- | ---: | ---: | ---: | ---: |
| Binary · M3 − M1 | 0 | +0.00 | +0.00514 | -0.00043 |
| Binary · M3 − M1 | 1 | +0.00 | -0.02494 | +0.00036 |
| Binary · M3 − M1 | 2 | +0.00 | -0.00333 | +0.00013 |
| Binary · M3 − M1 | 3 | +6.25 | +0.18464 | -0.00239 |
| Binary · M3 − M1 | 4 | +0.00 | +0.00479 | -0.00078 |
| Continuous · M3 − M1 | 0 | -0.00021 | +0.00334 | -0.00102 |
| Continuous · M3 − M1 | 1 | -0.00046 | -0.00210 | -0.00053 |
| Continuous · M3 − M1 | 2 | -0.00101 | -0.01765 | -0.00019 |
| Continuous · M3 − M1 | 3 | -0.00050 | -0.00497 | +0.00070 |
| Continuous · M3 − M1 | 4 | +0.00029 | +0.00161 | -0.00022 |
| Continuous · M4 − M2 | 0 | -0.01331 | -0.07660 | -0.00104 |
| Continuous · M4 − M2 | 1 | -0.01118 | -0.06989 | -0.00102 |
| Continuous · M4 − M2 | 2 | -0.01086 | -0.09208 | +0.00022 |
| Continuous · M4 − M2 | 3 | -0.01050 | -0.07010 | -0.00041 |
| Continuous · M4 − M2 | 4 | -0.01081 | -0.07509 | -0.00150 |

![Changes from diffusion for each seed, base objective, and dataset](../results/coupled/experiment1/figures/paired_effects.png)

Each dot is one paired difference. The solid line is zero and the dashed line is the paired mean. Vertical scales vary by panel so small changes remain visible. Binary seed 3 also had the largest selectivity gain (+0.18464). On continuous factors, adding diffusion to continuous hypercube reduced single-coordinate R² by 0.01050–0.01331 across seeds.

## What changes when one factor moves?

For each seed, rows correspond to the four latent factors A–D. The raw entry is the mean absolute change of an embedding coordinate when only that factor changes. Dividing a row by its sum gives the share of that factor’s response carried by each coordinate. A one-to-one permutation maximizes the sum of the four assigned shares. Selectivity is their mean. Matching happens separately in each run before averaging, so a coordinate permutation between seeds cannot blur the diagonal. Raw and normalized matrices are both available for every seed in the [response matrix table](../results/coupled/experiment1/tables/response_matrices.csv).

![Binary raw flip magnitudes and normalized response shares](../results/coupled/experiment1/figures/binary_heatmaps.png)

Binary scores use clean, one-factor flips across all 16 configurations. The average raw flip size is in the original embedding units. The diagonals in the lower panels display matched response concentration.

![Continuous raw sweep magnitudes and normalized response shares](../results/coupled/experiment1/figures/continuous_heatmaps.png)

Continuous scores use clean factor sweeps with 64 backgrounds and 41 grid values from −1 to +1. Each change is measured relative to that factor set to zero at the same background. Continuous hypercube’s diagonal shares fall from about 0.92–0.93 to about 0.85–0.86 with diffusion.

![Continuous factor-response curves and coordinate quantiles by method](../results/coupled/experiment1/figures/continuous_geometry.png)

Upper panels average the assigned-coordinate response and the mean of the three other responses over the four factors. Lines average five seeds and bands span their range. Lower panels show the mean empirical coordinate quantile across all 20 seed–coordinate combinations, with their range shaded (1st–99th percentiles shown). The dashed line in M2 and M4 is the uniform target. Across seeds and coordinates, the fraction of test embeddings outside [−1, 1] along a coordinate was 0.283% for M2 and 0.463% for M4. The underlying outputs are unbounded.

## Data, losses, and evaluation

Each seed defines four latent factors and a fixed map into 32 observed numbers. Binary factors take values −1 or +1. Continuous factors are independent uniform draws on [−1, 1]. Each observation contains a linear component and all six distinct pairwise products, with interaction coefficient 0.15. Two views share the same latent state and receive independent Gaussian noise with standard deviation 0.1 per observed component. The verified mixing map is shared across methods within a seed.

The encoder is a 32 → 64 → 4 multilayer perceptron with a GELU hidden activation. Every run uses 600 Adam updates at learning rate 0.003, batch size 128, and seeds 0–4. The shared alignment loss averages \(\|z_i-z'_i\|_2^2\) over pairs. Base regularizers are evaluated within each view and averaged over the views.

| ID | Training objective added to alignment |
| --- | --- |
| M0 | 0.08 × full SIGReg, with 32 normalized random projections. The implementation compares projected empirical characteristic functions to a standard Gaussian at 17 frequencies between 0 and 3. |
| M1 | Vertex attraction, the mean of \((z^2-1)^2\), plus 4 × the sum of the mean squared coordinate means and the mean squared discrepancy between the centered population covariance and \(I\). The covariance term includes the diagonal. |
| M2 | Coordinate-wise squared Wasserstein distance to \(\mathrm{Uniform}[-1,1]\), plus the same moment penalty with weight 4 and target covariance \(I/3\). The output layer is unbounded. |
| M3 | M1 plus the paired stochastic diffusion update below. |
| M4 | M2 plus the paired stochastic diffusion update below. |

For each observation pair, let \(a_i=(z_i+z'_i)/2\). The detached kernel is \(K_{ij}=\exp(-\|a_i-a_j\|^2/(2h^2))\). For each embedding coordinate, the vector of noise across the batch is drawn from \(\mathcal{N}(0,K)\). The surrogate \(-\sigma(2n)^{-1}\sum_i\langle \xi_i,z_i+z'_i\rangle\) gives both views the same direct gradient. Fixed, training-only GPU pilots set the bandwidth and noise strength. Rounded \((h,\sigma)\) values were (1.835, 0.07256) for binary vertex, (1.687, 0.10364) for continuous vertex, and (1.243, 0.05337) for continuous hypercube. Full diagnostics and exact settings are in the [binary pilot](../results/coupled/experiment1/raw/pilots/binary.json) and [continuous pilot](../results/coupled/experiment1/raw/pilots/continuous.json).

**Binary readout.** Each of the 16 states has 64 noisy replicates. Calibration chooses the coordinate permutation and signs that best recover the four binary labels. This rule is frozen and tested on fresh noisy views. Accuracy averages over factor decisions. Full linear and quadratic probes use standardized ridge readouts with sign thresholds. Binary quadratic features include the four coordinates and their six distinct pair products.

**Continuous readout.** Calibration and test each use 4,096 independent examples. A one-to-one assignment maximizes the sum of calibration R² for four one-coordinate affine regressions. Freeze the assignments and regressions, score on test data, and average R² over factors. The full linear probe uses all four coordinates. The continuous quadratic probe also includes their squares, distinct products, and an intercept. Probe assignments and response-selectivity assignments optimize different criteria and can differ within a run.

**Alignment scale.** Native alignment is mean squared Euclidean distance between the two augmented views. Scaling an embedding by \(\sqrt{3}\) triples that distance. The scaled diagnostic therefore reports 3 × native alignment for the uniform-target M2 and M4 and native alignment for the unit-variance-target M0, M1 and M3. The multiplier uses the target variance. It does not fit a normalization to the realized embeddings.

## Provenance and analysis files

The 25 baselines reuse archived weights. Binary probe results were taken from checksum-verified original run records, with fresh flip-response measurements on the frozen encoders. Continuous baselines were reevaluated on the deterministic calibration, test, and sweep panels. All 15 diffusion arms were newly trained. The saved mixing hashes agree across all methods within each seed.

**Numerical exception.** Continuous M3 seed 2 initially produced a nonfinite Cholesky factor at step 12 even though CUDA returned success. Its reported result is the completed 600-step retry with the finite-factor and gradient checks in `166922f`. The other 14 successful diffusion arms used `5d37e09`. The seeds, optimizer, and pilot parameters were preserved. The raw directory retains the original trace, matrix regression check, prior config and retry information. Interpret the five-seed result with this implementation difference in mind. [Seed-2 matrix check](../results/coupled/experiment1/raw/seed2-retry/matrix-check.json) · [Diagnostic trace](../results/coupled/experiment1/raw/seed2-retry/initial-numerical-trace.txt)

| File | Contents |
| --- | --- |
| [Run index](../results/coupled/experiment1/tables/runs.csv) | One row per method and seed with its raw metrics path, checkpoint path, checkpoint SHA-256, mixing SHA-256, source, and campaign revision. |
| [Per-seed results](../results/coupled/experiment1/tables/per_seed.csv) · [Method summaries](../results/coupled/experiment1/tables/method_summary.csv) | All saved scalar endpoints, plus continuous marginal diagnostics averaged over coordinates. Blank cells indicate a domain-specific metric. Summary SD uses the sample convention. |
| [All paired differences](../results/coupled/experiment1/tables/all_pairwise_deltas.csv) · [Diffusion paired summaries](../results/coupled/experiment1/tables/diffusion_paired_summary.csv) | Comparison minus base at the same seed for all method pairs, plus mean, sample SD and counts of positive, tied and negative differences for each diffusion comparison. All binary CSV accuracies and their differences are fractions. |
| [Response matrices](../results/coupled/experiment1/tables/response_matrices.csv) · [Continuous factor-specific probes](../results/coupled/experiment1/tables/continuous_probes.csv) | Factor and original coordinate identities, magnitudes, shares, and assignments. Derived CSV indices are one-based. Raw JSON `assignment` is zero-based and `coordinates_for_ABCD` is one-based. |
| [Sweep curves](../results/coupled/experiment1/tables/continuous_curves.csv) · [Marginal quantiles](../results/coupled/experiment1/tables/marginal_quantiles.csv) | Per-seed clean response curves by factor and coordinate, and all 101 saved quantiles for each coordinate. |
| [Analysis script](../results/coupled/experiment1/analysis.py) · [Completed run records](../results/coupled/experiment1/raw/completed-runs.json) | Rebuild all tables and plots with Python, NumPy and Matplotlib. Run `python analysis.py` from the extracted package. |

The bundle includes the original per-run JSON files, all 40 encoder checkpoints, the five verified generator snapshots, archive records, and synthetic-specific source snapshots. Under `source/`, `campaign-5d37e09` provides the campaign code and `seed2-166922f` contains the updated modules for the retry. The two baseline source directories contain the historical training and evaluation implementations. The per-example continuous predictions and full training minibatch streams were generated on demand. The saved checkpoints, code, and generator inputs support additional analyses. SHA-256 checksums for bundle files are in `MANIFEST.sha256`.
