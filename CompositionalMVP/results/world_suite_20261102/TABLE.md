# Seven-world suite: numerical results

Mean ± sample standard deviation across paired data/sensor/training seeds. Recovery R² uses a training-fitted one-coordinate readout for each true future variable. Higher is better; negative is possible. Prediction NMSE is lower-is-better. No test-time rematching.

## cross measurements

| World | Model | ID recovery R² | Unseen-combination recovery R² | Unseen-combination prediction NMSE | 20-step prediction NMSE |
|---|---|---:|---:|---:|---:|
| Linear rotation | cross | 0.630 ± 0.098 | -1.041 ± 1.430 | 0.048 ± 0.027 | 0.774 ± 0.502 |
| Linear rotation | quadratic | 0.662 ± 0.178 | -1.854 ± 1.090 | 0.043 ± 0.008 | 0.111 ± 0.033 |
| Linear rotation | mlp | 0.632 ± 0.060 | -0.243 ± 0.730 | 0.073 ± 0.029 | 5.319 ± 1.179 |
| Linear rotation | persistence (full sensor) | — | — | 0.068 ± 0.002 | — |
| Linear rotation | direct_linear (full sensor) | — | — | 0.023 ± 0.000 | — |
| Coupled springs | cross | 0.940 ± 0.051 | 0.840 ± 0.131 | 0.027 ± 0.012 | 0.956 ± 0.886 |
| Coupled springs | quadratic | 0.660 ± 0.241 | 0.199 ± 0.385 | 0.031 ± 0.006 | 0.392 ± 0.021 |
| Coupled springs | mlp | 0.613 ± 0.079 | -1.129 ± 1.119 | 0.479 ± 0.127 | 9.052 ± 2.510 |
| Coupled springs | persistence (full sensor) | — | — | 0.027 ± 0.001 | — |
| Coupled springs | direct_linear (full sensor) | — | — | 0.020 ± 0.001 | — |
| Three-species food chain | cross | 0.701 ± 0.111 | -0.877 ± 0.956 | 0.042 ± 0.006 | 0.256 ± 0.019 |
| Three-species food chain | quadratic | 0.682 ± 0.144 | -1.084 ± 0.658 | 0.033 ± 0.011 | 0.307 ± 0.043 |
| Three-species food chain | mlp | 0.695 ± 0.060 | -1.230 ± 0.142 | 0.079 ± 0.014 | 0.992 ± 0.260 |
| Three-species food chain | persistence (full sensor) | — | — | 0.110 ± 0.003 | — |
| Three-species food chain | direct_linear (full sensor) | — | — | 0.010 ± 0.001 | — |
| Cubic springs | cross | 0.942 ± 0.030 | 0.844 ± 0.095 | 0.021 ± 0.007 | 0.621 ± 0.177 |
| Cubic springs | quadratic | 0.709 ± 0.156 | 0.261 ± 0.453 | 0.035 ± 0.014 | 0.562 ± 0.140 |
| Cubic springs | mlp | 0.606 ± 0.187 | -0.733 ± 1.696 | 0.336 ± 0.148 | 7.773 ± 1.454 |
| Cubic springs | persistence (full sensor) | — | — | 0.083 ± 0.001 | — |
| Cubic springs | direct_linear (full sensor) | — | — | 0.067 ± 0.003 | — |
| Coupled pendulums | cross | 0.823 ± 0.079 | 0.353 ± 0.481 | 0.051 ± 0.020 | 0.637 ± 0.126 |
| Coupled pendulums | quadratic | 0.638 ± 0.091 | -0.404 ± 0.443 | 0.051 ± 0.016 | 0.671 ± 0.097 |
| Coupled pendulums | mlp | 0.658 ± 0.061 | -0.352 ± 0.559 | 0.301 ± 0.071 | 2.605 ± 0.931 |
| Coupled pendulums | persistence (full sensor) | — | — | 0.368 ± 0.004 | — |
| Coupled pendulums | direct_linear (full sensor) | — | — | 0.173 ± 0.006 | — |
| Elastic collisions | cross | 0.729 ± 0.039 | 0.091 ± 0.395 | 0.260 ± 0.074 | 2.049 ± 0.494 |
| Elastic collisions | quadratic | 0.732 ± 0.197 | -0.078 ± 0.700 | 0.226 ± 0.062 | 1.695 ± 0.166 |
| Elastic collisions | mlp | 0.631 ± 0.129 | -0.120 ± 0.252 | 0.416 ± 0.064 | 1.860 ± 0.266 |
| Elastic collisions | persistence (full sensor) | — | — | 0.354 ± 0.018 | — |
| Elastic collisions | direct_linear (full sensor) | — | — | 0.312 ± 0.008 | — |
| Lorenz dynamics | cross | 0.754 ± 0.054 | 0.017 ± 0.546 | 0.191 ± 0.035 | 0.979 ± 0.041 |
| Lorenz dynamics | quadratic | 0.747 ± 0.033 | -0.211 ± 0.327 | 0.188 ± 0.018 | 1.191 ± 0.313 |
| Lorenz dynamics | mlp | 0.644 ± 0.112 | -1.787 ± 2.432 | 0.249 ± 0.037 | 1.105 ± 0.127 |
| Lorenz dynamics | persistence (full sensor) | — | — | 2.131 ± 0.088 | — |
| Lorenz dynamics | direct_linear (full sensor) | — | — | 0.883 ± 0.031 | — |

## fourier measurements

| World | Model | ID recovery R² | Unseen-combination recovery R² | Unseen-combination prediction NMSE | 20-step prediction NMSE |
|---|---|---:|---:|---:|---:|
| Linear rotation | cross | 0.527 ± 0.075 | -1.468 ± 1.557 | 0.586 ± 0.186 | 3.164 ± 1.086 |
| Linear rotation | quadratic | 0.515 ± 0.068 | -1.054 ± 0.576 | 0.395 ± 0.124 | 2.634 ± 0.751 |
| Linear rotation | mlp | 0.593 ± 0.172 | -1.888 ± 2.189 | 0.431 ± 0.084 | 2.319 ± 1.137 |
| Linear rotation | persistence (full sensor) | — | — | 0.153 ± 0.044 | — |
| Linear rotation | direct_linear (full sensor) | — | — | 0.320 ± 0.044 | — |
| Coupled springs | cross | 0.440 ± 0.143 | -0.932 ± 1.222 | 0.435 ± 0.237 | 3.513 ± 1.304 |
| Coupled springs | quadratic | 0.540 ± 0.154 | -1.230 ± 0.429 | 0.402 ± 0.164 | 3.432 ± 0.844 |
| Coupled springs | mlp | 0.528 ± 0.150 | -1.343 ± 0.578 | 0.426 ± 0.152 | 2.979 ± 0.278 |
| Coupled springs | persistence (full sensor) | — | — | 0.070 ± 0.007 | — |
| Coupled springs | direct_linear (full sensor) | — | — | 0.098 ± 0.007 | — |
| Three-species food chain | cross | 0.605 ± 0.049 | 0.125 ± 0.279 | 0.350 ± 0.148 | 1.099 ± 0.018 |
| Three-species food chain | quadratic | 0.564 ± 0.080 | -0.698 ± 0.930 | 0.300 ± 0.099 | 0.994 ± 0.060 |
| Three-species food chain | mlp | 0.535 ± 0.130 | -0.795 ± 0.483 | 0.498 ± 0.140 | 1.039 ± 0.067 |
| Three-species food chain | persistence (full sensor) | — | — | 0.262 ± 0.006 | — |
| Three-species food chain | direct_linear (full sensor) | — | — | 0.169 ± 0.073 | — |
| Cubic springs | cross | 0.436 ± 0.165 | -0.791 ± 1.099 | 0.433 ± 0.167 | 2.734 ± 0.820 |
| Cubic springs | quadratic | 0.527 ± 0.081 | -1.230 ± 0.373 | 0.390 ± 0.104 | 2.060 ± 0.200 |
| Cubic springs | mlp | 0.552 ± 0.128 | -0.605 ± 0.503 | 0.404 ± 0.051 | 2.704 ± 0.096 |
| Cubic springs | persistence (full sensor) | — | — | 0.180 ± 0.058 | — |
| Cubic springs | direct_linear (full sensor) | — | — | 0.192 ± 0.020 | — |
| Coupled pendulums | cross | 0.488 ± 0.179 | -1.299 ± 1.361 | 0.558 ± 0.097 | 1.462 ± 0.281 |
| Coupled pendulums | quadratic | 0.507 ± 0.084 | -1.517 ± 1.639 | 0.685 ± 0.351 | 2.091 ± 0.682 |
| Coupled pendulums | mlp | 0.486 ± 0.078 | -0.562 ± 0.259 | 0.415 ± 0.016 | 1.987 ± 0.644 |
| Coupled pendulums | persistence (full sensor) | — | — | 0.858 ± 0.480 | — |
| Coupled pendulums | direct_linear (full sensor) | — | — | 0.556 ± 0.094 | — |
| Elastic collisions | cross | 0.465 ± 0.051 | -1.107 ± 0.862 | 0.617 ± 0.162 | 1.892 ± 0.030 |
| Elastic collisions | quadratic | 0.401 ± 0.162 | -1.238 ± 1.754 | 0.577 ± 0.136 | 1.891 ± 0.201 |
| Elastic collisions | mlp | 0.479 ± 0.090 | -1.108 ± 0.889 | 0.629 ± 0.109 | 1.883 ± 0.360 |
| Elastic collisions | persistence (full sensor) | — | — | 0.406 ± 0.066 | — |
| Elastic collisions | direct_linear (full sensor) | — | — | 0.411 ± 0.066 | — |
| Lorenz dynamics | cross | 0.520 ± 0.049 | -0.971 ± 0.510 | 0.686 ± 0.253 | 1.082 ± 0.152 |
| Lorenz dynamics | quadratic | 0.593 ± 0.082 | -1.988 ± 1.806 | 0.552 ± 0.023 | 1.218 ± 0.511 |
| Lorenz dynamics | mlp | 0.567 ± 0.134 | -1.519 ± 1.634 | 0.679 ± 0.283 | 1.133 ± 0.107 |
| Lorenz dynamics | persistence (full sensor) | — | — | 2.146 ± 0.411 | — |
| Lorenz dynamics | direct_linear (full sensor) | — | — | 0.930 ± 0.022 | — |

