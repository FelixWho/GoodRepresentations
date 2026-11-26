# Static encoder experiment: numerical results

All targets describe another augmented view of the SAME snapshot. No temporal prediction. Means ± sample SD over paired seeds; assignments/probe coefficients fitted on training data only.

## Frozen teachers

| Observation | Seed | ID linear factor R² | ID nonlinear factor R² | Held-out nonlinear factor R² | View disagreement |
|---|---:|---:|---:|---:|---:|
| linear | 0 | 0.999 | 1.000 | 0.953 | 0.0001 |
| linear | 1 | 0.999 | 1.000 | 0.953 | 0.0001 |
| linear | 2 | 0.999 | 1.000 | 0.948 | 0.0001 |
| nonlinear | 0 | 0.960 | 0.998 | 0.913 | 0.0002 |
| nonlinear | 1 | 0.995 | 0.999 | 0.941 | 0.0002 |
| nonlinear | 2 | 0.980 | 0.999 | 0.917 | 0.0002 |

## linear observations, 3 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.623 ± 0.004 | 0.592 ± 0.148 | -1.668 ± 1.677 | -0.116 ± 0.421 | -13.371 ± 2.040 | 0.177 ± 0.040 |
| cross | 0.263 ± 0.008 | 0.580 ± 0.062 | -1.005 ± 1.627 | 0.403 ± 0.930 | -5.307 ± 5.948 | 0.504 ± 0.125 |
| squares | 0.029 ± 0.022 | 0.476 ± 0.016 | -1.545 ± 0.912 | 0.684 ± 0.242 | 0.671 ± 0.198 | 0.179 ± 0.108 |
| neural | 0.002 ± 0.000 | 0.710 ± 0.090 | -0.138 ± 0.661 | 0.953 ± 0.023 | 0.101 ± 0.303 | 0.119 ± 0.019 |

## linear observations, 5 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.372 ± 0.008 | 0.628 ± 0.098 | -1.693 ± 1.138 | 0.728 ± 0.139 | -13.583 ± 5.150 | 0.574 ± 0.115 |
| cross | 0.003 ± 0.000 | 0.806 ± 0.035 | 0.035 ± 0.607 | 0.948 ± 0.035 | 0.463 ± 0.333 | 0.954 ± 0.005 |
| squares | 0.002 ± 0.000 | 0.694 ± 0.074 | -0.452 ± 1.556 | 0.927 ± 0.062 | 0.218 ± 0.361 | 0.886 ± 0.057 |
| neural | 0.001 ± 0.000 | 0.632 ± 0.112 | -2.711 ± 2.219 | 0.949 ± 0.008 | -0.733 ± 0.983 | 0.824 ± 0.091 |

## nonlinear observations, 3 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.626 ± 0.009 | 0.263 ± 0.067 | -2.084 ± 0.882 | -1.703 ± 1.119 | -6.645 ± 4.418 | 0.134 ± 0.040 |
| cross | 0.308 ± 0.048 | 0.470 ± 0.119 | -1.644 ± 0.446 | -2.387 ± 2.433 | -5.993 ± 3.836 | 0.640 ± 0.129 |
| squares | 0.209 ± 0.028 | 0.295 ± 0.053 | -2.450 ± 0.811 | -2.368 ± 0.737 | -5.011 ± 1.871 | 0.108 ± 0.039 |
| neural | 0.075 ± 0.011 | 0.352 ± 0.127 | -2.793 ± 1.682 | -0.660 ± 0.755 | -9.157 ± 2.611 | 0.272 ± 0.141 |

## nonlinear observations, 5 primitives

| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |
|---|---:|---:|---:|---:|---:|---:|
| sums | 0.369 ± 0.015 | 0.435 ± 0.080 | -1.156 ± 1.746 | -0.891 ± 1.807 | -10.377 ± 6.468 | 0.341 ± 0.124 |
| cross | 0.019 ± 0.008 | 0.504 ± 0.150 | -2.754 ± 0.652 | -0.162 ± 1.128 | -9.868 ± 4.631 | 0.723 ± 0.048 |
| squares | 0.012 ± 0.003 | 0.505 ± 0.062 | -2.436 ± 0.471 | 0.225 ± 0.454 | -10.030 ± 4.463 | 0.467 ± 0.042 |
| neural | 0.002 ± 0.000 | 0.632 ± 0.102 | -0.945 ± 1.317 | 0.483 ± 0.429 | -12.570 ± 2.475 | 0.696 ± 0.106 |
