# Initial experiments and restricted benchmarks

These are the earlier exploratory runs and deterministic benchmarks. The
[140-run empirical report](../EMPIRICAL_REPORT.md) is the main empirical result.
The runs below use shorter training and different learning rates, so their
residual variances should not be compared as if only the random seed changed.

The restricted benchmark optimizes two variances, one per factor group. The
initial empirical runs optimize every entry of a dense encoder matrix. See
[the model guide](MODEL.md) for these distinctions and metric definitions.

## Restricted benchmark

The deterministic restricted benchmark at \(d=4096,N=256\) is:

| Objective optimized | Good variance | Weaker variance | Random objective | Spectral objective |
|---|---:|---:|---:|---:|
| Random slicing | 1.871394 | 0 | 0.248751 | 3.269846 |
| Spectral control | 0.935610 | 0.886150 | 0.337740 | 0.338976 |

Six starting points were used. Doubling the quadrature order from 48 to 96
changes these objective values by less than \(10^{-10}\).

## Initial unrestricted training

Unrestricted empirical training used \(d=128,N=32\), seeds 0, 1, 2, 3000 Adam
steps, 64 directions, dense orthogonal initialization, no weight decay, and a
cosine learning-rate schedule from 0.01 to 0.0005. Below, uncertainties are
sample standard deviations across the three seeds:

| Training method | Good variance | Weaker variance | Participation ratio | Expected random objective | Expected spectral objective |
|---|---:|---:|---:|---:|---:|
| Random slicing | 1.26739 ± 0.00371 | 0.020885 ± 0.000035 | 49.23 ± 0.24 | 0.215914 ± 0.000192 | 0.530843 ± 0.001473 |
| Spectral control | 0.64699 ± 0.00107 | 0.489982 ± 0.001173 | 124.43 ± 0.07 | 0.260990 ± 0.000082 | 0.266718 ± 0.000007 |

Final evaluation integrates out the batch exactly and averages 32,768 independent
fresh directions. The mean Monte Carlo standard errors for the random objective
are approximately 0.000119 and 0.000019, respectively; they are distinct from
the between-seed deviations above. Spectral evaluation and alignment are exact
for each saved matrix. Both methods use common evaluation directions per seed
to support cross-comparison.

![Unrestricted empirical training diagnostics](../results/empirical_d128_n32/diagnostics_n32.png)

The two-variance benchmark objectives at this smaller setting are 0.212115
(random) and 0.264737 (spectral), so empirical training still has an optimization
gap. Additional runs with analytic batch expectations, one seed at \(N=8,32\),
are saved in `SIGReg/results/expected_d128`. At \(N=32\), random training suppresses
the weaker variance to the float32 numerical floor and reaches an estimated
objective 0.211979 with standard error 0.000097; the small apparent improvement
over the restricted benchmark is within the integration uncertainty. Spectral
training reaches 0.2647365194365, matching its scalar benchmark.

The sufficient collapse certificate is **not** satisfied at \(d=128,N=32\):
\(130<387.9751\). It is satisfied for the additional \(N=8\) setting.
These stochastic runs do not prove global convergence or exact algebraic rank.
The participation ratio is not matrix rank or entropy-based RankMe. Small
nonzero singular values also do not prove information loss under noiseless,
unregularized decoding of an invertible linear map.

## Restricted parameter sweeps

The main restricted sweep contains 378 fits over dimension, batch size, and
regularization weight. Another 72 fits vary the correlation gap and group
fraction. The maximum 96-versus-192-node objective difference is below
\(9\times10^{-16}\), and maximum projected first-order residual is below
\(4\times10^{-8}\). None contradicts the theorem's sufficient conditions.
These are numerical restricted fits, not global certificates for unrestricted
matrices.

![Restricted variance sweep with theorem certificate](../results/sweep_a0.5_g0.6_b0.2.png)

