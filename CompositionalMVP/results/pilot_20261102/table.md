| World | Method | ID NMSE | OOD NMSE | ID factor alignment | OOD rollout 20 NMSE |
|---|---|---:|---:|---:|---:|
| lorenz_cross | affine | 0.5050 ± 0.0018 | 0.7562 ± 0.0602 | 0.6516 ± 0.1489 | 0.9280 ± 0.1378 |
| lorenz_cross | cross | 0.1054 ± 0.0712 | 0.3631 ± 0.1868 | 0.6118 ± 0.3790 | 0.8154 ± 0.0207 |
| lorenz_cross | cross_sparse | 0.1061 ± 0.0710 | 0.3652 ± 0.1872 | 0.6098 ± 0.3790 | 0.8189 ± 0.0205 |
| lorenz_cross | quadratic | 0.0648 ± 0.0474 | 0.3537 ± 0.1457 | 0.6350 ± 0.2042 | 0.9409 ± 0.1116 |
| lorenz_cross | mlp | 0.0342 ± 0.0408 | 0.1827 ± 0.0598 | 0.8053 ± 0.2425 | 0.7504 ± 0.1776 |
| lorenz_cross | persistence (no bottleneck) | 0.2106 | 0.0199 | — | — |
| lorenz_cross | direct_linear (no bottleneck) | 0.0232 | 0.0335 | — | — |
| lorenz_dense | affine | 0.6667 ± 0.0035 | 0.7699 ± 0.1167 | 0.3401 ± 0.1887 | 1.0751 ± 0.0716 |
| lorenz_dense | cross | 0.4037 ± 0.0277 | 0.7132 ± 0.1840 | 0.4189 ± 0.1279 | 1.0763 ± 0.0654 |
| lorenz_dense | cross_sparse | 0.4032 ± 0.0277 | 0.7150 ± 0.1922 | 0.4222 ± 0.1381 | 1.0806 ± 0.0495 |
| lorenz_dense | quadratic | 0.1602 ± 0.0027 | 0.5210 ± 0.0560 | 0.5603 ± 0.1052 | 0.9709 ± 0.1559 |
| lorenz_dense | mlp | 0.0482 ± 0.0411 | 0.2610 ± 0.0715 | 0.6879 ± 0.1648 | 0.9714 ± 0.1678 |
| lorenz_dense | persistence (no bottleneck) | 0.3250 | 0.0304 | — | — |
| lorenz_dense | direct_linear (no bottleneck) | 0.0137 | 0.0504 | — | — |
| one_factor | affine | 0.5032 ± 0.0035 | 1.0003 ± 0.0035 | 0.6556 ± 0.1260 | 0.9999 ± 0.0043 |
| one_factor | cross | 0.1052 ± 0.0716 | 0.9558 ± 0.0259 | 0.8344 ± 0.0355 | 0.9737 ± 0.0174 |
| one_factor | cross_sparse | 0.1056 ± 0.0714 | 0.9555 ± 0.0243 | 0.8364 ± 0.0326 | 0.9735 ± 0.0165 |
| one_factor | quadratic | 0.0063 ± 0.0002 | 0.9029 ± 0.0083 | 0.6723 ± 0.0889 | 0.9382 ± 0.0075 |
| one_factor | mlp | 0.0018 ± 0.0005 | 0.8941 ± 0.0074 | 0.7878 ± 0.1388 | 0.9308 ± 0.0051 |
| one_factor | persistence (no bottleneck) | 0.0226 | 0.0034 | — | — |
| one_factor | direct_linear (no bottleneck) | 0.0016 | 0.0209 | — | — |
