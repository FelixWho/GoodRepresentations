# Hypercube geometry and coordinate specialization

## 1. Vertex hypercube factorization — complete

Four binary factors determine 16 clean 32-dimensional observations. The original generator mixes the factors and all six pairwise interactions, with interaction coefficient 0.15. Each view adds independent Gaussian noise with standard deviation 0.1. The two methods trained the same 32–64–4 GELU encoder on paired seeds 0–4. The settings are full SIGReg at weight 0.08 and vertex attraction at weight 1 plus mean/covariance matching at weight 4.

| Method | Single-coordinate recovery | Linear probe | Quadratic probe | Occupied vertices out of 16 |
| --- | ---: | ---: | ---: | ---: |
| Full SIGReg | 88.69% ± 7.64 | 100.00% ± 0.00 | 100.00% ± 0.00 | 15.4 ± 1.34 |
| Hypercube + moments | 96.25% ± 5.59 | 98.62% ± 2.74 | 99.11% ± 1.81 | 13.6 ± 3.58 |

Entries give means and sample standard deviations across five seeds. Accuracy measures average over the four factors. Each single-coordinate readout uses a distinct coordinate and a sign orientation selected on a calibration noise panel. Linear and quadratic probes use all four coordinates. Occupancy counts distinct thresholded sign patterns on held-out noisy views.

The vertex model gives better average accuracy when each factor must be read from its own coordinate. Both methods preserve most factor information under a linear readout. These are fresh noisy views of the same 16 configurations. Source data are the original [per-seed measurements](../results/exp2_factorization/per_seed.csv) and [aggregate table](../results/exp2_factorization/summary.csv), archived under the historical name exp2_factorization.

## 2. Factor-response visualization — complete

Flipping a single factor on clean inputs produced mean matched response selectivity of **0.8780 ± 0.1074** for hypercube + moments and **0.4934 ± 0.0765** for full SIGReg. The vertex model scored higher on all five paired seeds. The score measures what share of the change falls in a uniquely assigned coordinate. Raw responses give the magnitude of each change. [Protocol](factor_response.md) · [Per-seed report](../results/factor_response/results.md) · [Heatmaps](../results/factor_response/factor_response.png) · [Raw responses](../results/factor_response/raw_responses.csv)

## 3. Continuous factors — training and evaluation implemented

The four latent factors are independent uniform draws on the interval from −1 to 1. Each seed uses the same observation directions as the verified binary study. The ten linear and pairwise terms are orthogonal on the 16 binary corners. Multiplying their transposed design matrix by the archived clean observations and dividing by 16 recovers the coefficients, including the original interaction weight. The loader verifies the snapshot checksum and corner reconstruction. Two views of a continuous state receive independent Gaussian noise with standard deviation 0.1.

For each of seeds 0–4, train four encoders with the same initialization and stream of paired observations. Each is a 32–64–4 GELU MLP, trained with Adam at 0.003 for 600 steps with batch size 128. Factor labels are reserved for evaluation. Each loss is the usual paired-view alignment plus one regularizer, computed separately for each view and averaged.

| Method ID | Encoder output | Regularizer |
| --- | --- | --- |
| `sigreg` | Unbounded | Original full SIGReg, weight 0.08, 32 random projections |
| `moments` | Unbounded | Original vertex attraction plus weight 4 on mean and covariance matching to zero and the identity |
| `uniform_moments` | Unbounded | Marginal uniform matching plus weight 4 on mean and covariance matching to zero and one-third of the identity |
| `bounded_uniform_cov` | Final elementwise tanh | Marginal uniform matching plus weight 4 on the average squared off-diagonal covariance |

For a single view, let \(U=d^{-1}\sum_i W_2^2(\hat P_{Z_i},\mathrm{Uniform}[-1,1])\). With \(n\) observations, let \(q_k=(2k-1)/n-1\) be the uniform quantile at the middle of the \(k\)-th equal-mass interval. The exact squared distance for a coordinate is \(n^{-1}\sum_k(z_{(k)}-q_k)^2+1/(3n^2)\). Both variants give \(U\) weight 1. We use centered population covariance within each view, consistent with the vertex baseline.

- For `uniform_moments`, the additional penalty is \(4[d^{-1}\sum_i \bar z_i^2 + d^{-2}\sum_{ij}(C_{ij}-\delta_{ij}/3)^2]\).
- For `bounded_uniform_cov`, the additional penalty is \(4[d(d-1)]^{-1}\sum_{i\ne j} C_{ij}^2\). All computations use the post-tanh output. The comparison with the unbounded variant changes both the output parameterization and the covariance penalty.

**Alignment scale.** Training uses raw squared Euclidean alignment for all methods, preserving the original trade-off with each regularizer. For comparison we record both `alignment` in native units and `alignment_unit_variance`, equal to raw alignment divided by the target coordinate variance. This multiplies the continuous variants’ squared alignment by three, equivalent to evaluating alignment on \(\sqrt{3}Z\). The baselines use target variance one. Probes, factor-response curves and distribution diagnostics use native embeddings.

The following are evaluation defaults, fixed across methods:

- Draw 4,096 calibration and 4,096 independent test states per seed, using random streams reserved for evaluation. Use one noisy view of each for probes. Fit affine single-coordinate regressions on calibration data and choose the one-to-one assignment maximizing summed calibration R². Fit a second affine probe using all four coordinates by least squares. Freeze all coefficients, intercepts and assignments before reporting per-factor and mean test R². Negative test scores are retained.
- For each factor, sweep 41 equally spaced values from −1 to 1 at 64 fixed background configurations. Plot each coordinate’s mean absolute change from setting that factor to zero at the same background. Use clean observations so the curves isolate factor changes.
- On the test panel, measure alignment as the mean squared Euclidean distance between the two noisy-view embeddings. Report coordinate means, standard deviations, covariance, fractions outside the interval, and mean distance to the nearer endpoint. These are descriptive diagnostics. Reserve the input RNG offsets 10,000, 20,000 and 30,000 plus seed for calibration, test and curve backgrounds respectively.

From the repository root, check the data for one seed:

```bash
python -m hypercube.exp3_continuous.run --seed 0
```

Run the comparison with the verified input snapshots available locally or supplied via `--inputs`:

```bash
python -m hypercube.exp3_continuous.train --device cuda --seeds 0 1 2 3 4
```

This runs all 20 method/seed combinations sequentially and writes per-seed and aggregate CSVs under `hypercube/results/continuous`. Each run directory holds its final encoder, metrics and curves. The checkpoint records method, seed, mixing-coefficient digest, loss weights, training protocol version and optimizer settings. The standalone evaluator verifies the mixing digest for method-tagged checkpoints. A repeat with matching checkpoint settings reevaluates the saved weights. Use a distinct output directory for an alternative training budget.

The evaluator checks that the recorded dataset is `hypercube/exp3_continuous` and that the recorded seed matches `--seed` before scoring. Supply a separate output directory per method and seed.

```bash
python -m hypercube.exp3_continuous.run --seed 0 --checkpoint /path/to/encoder.pt \
    --output hypercube/results/continuous/METHOD/seed-0
```

The evaluator writes metrics.json, response_curves.csv and response_curves.png. The suite summarizes both recovery scores and both alignment measures across matching seeds with means and sample standard deviations. [Dataset](../exp3_continuous/data.py) · [Evaluation](../exp3_continuous/evaluation.py)
