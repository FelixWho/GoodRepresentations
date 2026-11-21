# Static encoder experiment: numerical results

All targets describe another augmented view of the SAME snapshot. No temporal prediction. Means ± sample SD over paired seeds; assignments/probe coefficients fitted on training data only.

## Frozen teachers

| Observation | Seed | ID linear factor R² | ID nonlinear factor R² | Held-out nonlinear factor R² | View disagreement |
|---|---:|---:|---:|---:|---:|
| linear | 0 | 0.986 | 0.992 | 0.823 | 0.9207 |
| linear | 1 | 0.984 | 0.994 | 0.782 | 0.9369 |
| linear | 2 | 0.983 | 0.992 | 0.817 | 1.0352 |
| nonlinear | 0 | 0.573 | 0.965 | -2.081 | 0.0018 |
| nonlinear | 1 | 0.831 | 0.988 | 0.566 | 0.0024 |
| nonlinear | 2 | 0.540 | 0.977 | -0.294 | 0.0029 |

## linear observations, 3 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.627 ± 0.002 | 0.684 ± 0.150 | -0.845 ± 1.649 | 0.838 ± 0.057 | -12.079 ± 0.236 | 0.060 ± 0.034 |
| cross | 0.511 ± 0.027 | 0.518 ± 0.087 | -1.472 ± 1.117 | 0.238 ± 0.482 | -4.577 ± 2.545 | 0.721 ± 0.013 |
| squares | 0.506 ± 0.033 | 0.412 ± 0.037 | -2.117 ± 1.371 | -0.539 ± 1.117 | -2.860 ± 1.806 | 0.347 ± 0.105 |
| neural | 0.483 ± 0.036 | 0.577 ± 0.050 | -0.366 ± 0.221 | 0.822 ± 0.034 | -11.624 ± 2.198 | 0.134 ± 0.062 |

## linear observations, 5 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.501 ± 0.028 | 0.612 ± 0.057 | -0.816 ± 1.041 | 0.883 ± 0.018 | -11.060 ± 1.830 | 0.568 ± 0.062 |
| cross | 0.484 ± 0.037 | 0.689 ± 0.018 | 0.112 ± 0.164 | 0.842 ± 0.048 | -6.802 ± 7.656 | 0.854 ± 0.060 |
| squares | 0.483 ± 0.036 | 0.740 ± 0.025 | -0.330 ± 0.421 | 0.848 ± 0.021 | -10.008 ± 4.419 | 0.899 ± 0.100 |
| neural | 0.484 ± 0.036 | 0.726 ± 0.121 | 0.045 ± 0.381 | 0.851 ± 0.024 | -11.327 ± 3.220 | 0.887 ± 0.061 |

## nonlinear observations, 3 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.639 ± 0.011 | 0.160 ± 0.043 | -3.722 ± 0.588 | -2.990 ± 1.671 | -4.124 ± 3.072 | 0.045 ± 0.018 |
| cross | 0.420 ± 0.019 | 0.228 ± 0.063 | -2.667 ± 0.634 | -2.605 ± 0.378 | -4.543 ± 0.509 | 0.367 ± 0.277 |
| squares | 0.328 ± 0.036 | 0.339 ± 0.049 | -2.106 ± 1.088 | -2.049 ± 1.073 | -4.198 ± 2.388 | 0.104 ± 0.036 |
| neural | 0.190 ± 0.054 | 0.332 ± 0.206 | -2.599 ± 1.137 | -1.907 ± 0.604 | -5.820 ± 1.947 | 0.072 ± 0.048 |

## nonlinear observations, 5 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.367 ± 0.017 | 0.223 ± 0.066 | -2.421 ± 0.768 | -1.572 ± 0.291 | -5.903 ± 4.115 | 0.093 ± 0.006 |
| cross | 0.074 ± 0.021 | 0.492 ± 0.015 | -2.462 ± 0.586 | -0.900 ± 0.716 | -7.084 ± 5.523 | 0.690 ± 0.105 |
| squares | 0.043 ± 0.010 | 0.399 ± 0.055 | -2.619 ± 0.904 | -0.912 ± 0.672 | -8.033 ± 4.734 | 0.522 ± 0.048 |
| neural | 0.031 ± 0.016 | 0.403 ± 0.223 | -1.277 ± 1.105 | -1.626 ± 1.308 | -6.647 ± 3.979 | 0.388 ± 0.168 |
