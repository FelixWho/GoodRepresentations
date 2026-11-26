# Posthoc source representation diagnostics

Frozen source observations, exposed codes and local CNN logits only; no target calibration, learned probe, training or primary-gate changes.

The leaf-only permutation is a diagnostic of retained primitive distinctions. It is not substituted for the single global permutation used by the primary compositionality test. NMI uses the geometric mean of value and code entropies.

| Condition | Completed | Median used leaf states | Best leaf-only accuracy | Primary global leaf accuracy | Leaf MI bits | NMI | Source root |
|---|---:|---:|---:|---:|---:|---:|---:|
| reuse | 9/9 | 4.000 | 0.571 | 0.571 | 1.839 | 0.809 | 0.243 |
| ordinary | 9/9 | 4.000 | 0.571 | 0.571 | 1.839 | 0.809 | 0.243 |
| blocked | 9/9 | 4.000 | 0.571 | 0.571 | 1.839 | 0.809 | 0.245 |

Paired differences below are transfer minus control, with source data and initialization paired; they are posthoc descriptive diagnostics.

| Control | Completed pairs | Median leaf accuracy difference | Median NMI difference | Median source root difference |
|---|---:|---:|---:|---:|
| ordinary | 9/9 | 0.000 | 0.000 | -0.002 |
| blocked | 9/9 | 0.000 | 0.000 | 0.000 |

| Renderer | Seed | Condition | Used leaf states | Best leaf-only accuracy | Primary global leaf accuracy | Leaf MI bits | NMI | Source root |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 17 | reuse | 4/7 | 0.571 | 0.571 | 1.839 | 0.809 | 0.265 |
| 0 | 29 | reuse | 3/7 | 0.429 | 0.429 | 1.151 | 0.640 | 0.222 |
| 0 | 43 | reuse | 3/7 | 0.429 | 0.429 | 1.383 | 0.702 | 0.243 |
| 0 | 17 | ordinary | 4/7 | 0.571 | 0.571 | 1.839 | 0.809 | 0.264 |
| 0 | 29 | ordinary | 3/7 | 0.429 | 0.429 | 1.382 | 0.702 | 0.249 |
| 0 | 43 | ordinary | 3/7 | 0.429 | 0.429 | 1.383 | 0.702 | 0.243 |
| 0 | 17 | blocked | 4/7 | 0.571 | 0.571 | 1.839 | 0.809 | 0.265 |
| 0 | 29 | blocked | 3/7 | 0.429 | 0.429 | 1.151 | 0.640 | 0.224 |
| 0 | 43 | blocked | 3/7 | 0.429 | 0.429 | 1.383 | 0.702 | 0.245 |
| 1 | 17 | reuse | 5/7 | 0.714 | 0.714 | 2.134 | 0.872 | 0.317 |
| 1 | 29 | reuse | 2/7 | 0.286 | 0.286 | 0.594 | 0.460 | 0.187 |
| 1 | 43 | reuse | 4/7 | 0.571 | 0.571 | 1.844 | 0.811 | 0.253 |
| 1 | 17 | ordinary | 5/7 | 0.714 | 0.714 | 2.134 | 0.872 | 0.335 |
| 1 | 29 | ordinary | 2/7 | 0.286 | 0.286 | 0.594 | 0.460 | 0.189 |
| 1 | 43 | ordinary | 4/7 | 0.571 | 0.571 | 1.844 | 0.811 | 0.232 |
| 1 | 17 | blocked | 5/7 | 0.714 | 0.714 | 2.134 | 0.872 | 0.317 |
| 1 | 29 | blocked | 2/7 | 0.286 | 0.286 | 0.594 | 0.460 | 0.187 |
| 1 | 43 | blocked | 4/7 | 0.571 | 0.571 | 1.844 | 0.811 | 0.253 |
| 2 | 17 | reuse | 4/7 | 0.571 | 0.571 | 1.841 | 0.810 | 0.236 |
| 2 | 29 | reuse | 3/7 | 0.429 | 0.429 | 1.449 | 0.719 | 0.236 |
| 2 | 43 | reuse | 4/7 | 0.571 | 0.571 | 1.951 | 0.834 | 0.272 |
| 2 | 17 | ordinary | 4/7 | 0.571 | 0.571 | 1.841 | 0.810 | 0.223 |
| 2 | 29 | ordinary | 3/7 | 0.429 | 0.429 | 1.380 | 0.701 | 0.240 |
| 2 | 43 | ordinary | 4/7 | 0.571 | 0.571 | 1.951 | 0.834 | 0.283 |
| 2 | 17 | blocked | 4/7 | 0.571 | 0.571 | 1.841 | 0.810 | 0.236 |
| 2 | 29 | blocked | 3/7 | 0.429 | 0.429 | 1.380 | 0.701 | 0.242 |
| 2 | 43 | blocked | 4/7 | 0.571 | 0.571 | 1.951 | 0.834 | 0.272 |

## Concrete information-loss witnesses

Each pair below consists of two already-observed source images with the same visible layout. Exactly one true primitive value differs; all exposed part and compound codes are identical, while the observed root outcomes differ. Any deterministic readout of that complete representation must give the same answer for both. This certificate is independent of code permutation, mutual information estimates, or readout capacity. No new world interventions or training pairs are constructed.

| Renderer | Seed | Condition | Public source | Rows | True leaf values | Public outcomes | Identical full code vector |
|---|---:|---|---:|---|---|---|---|
| 0 | 17 | reuse | 0 | [17, 26] | [[2, 2, 6], [4, 2, 6]] | [3, 0] | [1, 1, 2, 2, 0] |
| 0 | 29 | reuse | 0 | [10, 19] | [[2, 1, 3], [5, 1, 3]] | [5, 1] | [1, 1, 2, 1, 4] |
| 0 | 43 | reuse | 0 | [13, 22] | [[3, 4, 0], [2, 4, 0]] | [5, 1] | [5, 1, 5, 4, 5] |
| 0 | 17 | ordinary | 0 | [17, 26] | [[2, 2, 6], [4, 2, 6]] | [3, 0] | [1, 1, 2, 2, 0] |
| 0 | 29 | ordinary | 0 | [17, 26] | [[2, 2, 6], [4, 2, 6]] | [3, 0] | [4, 4, 1, 1, 2] |
| 0 | 43 | ordinary | 0 | [13, 22] | [[3, 4, 0], [2, 4, 0]] | [5, 1] | [5, 1, 5, 4, 5] |
| 0 | 17 | blocked | 0 | [17, 26] | [[2, 2, 6], [4, 2, 6]] | [3, 0] | [1, 1, 2, 2, 0] |
| 0 | 29 | blocked | 0 | [10, 19] | [[2, 1, 3], [5, 1, 3]] | [5, 1] | [1, 1, 2, 1, 4] |
| 0 | 43 | blocked | 0 | [13, 22] | [[3, 4, 0], [2, 4, 0]] | [5, 1] | [5, 1, 1, 4, 1] |
| 1 | 17 | reuse | 1 | [16, 30] | [[2, 1, 2], [1, 1, 2]] | [4, 3] | [1, 1, 1, 1, 3] |
| 1 | 29 | reuse | 1 | [0, 3] | [[3, 2, 4], [4, 2, 4]] | [3, 5] | [4, 4, 3, 4, 0] |
| 1 | 43 | reuse | 1 | [0, 3] | [[3, 2, 4], [4, 2, 4]] | [3, 5] | [1, 0, 6, 1, 4] |
| 1 | 17 | ordinary | 1 | [16, 30] | [[2, 1, 2], [1, 1, 2]] | [4, 3] | [1, 1, 1, 1, 3] |
| 1 | 29 | ordinary | 1 | [0, 3] | [[3, 2, 4], [4, 2, 4]] | [3, 5] | [4, 4, 1, 4, 0] |
| 1 | 43 | ordinary | 1 | [0, 3] | [[3, 2, 4], [4, 2, 4]] | [3, 5] | [1, 0, 5, 1, 2] |
| 1 | 17 | blocked | 1 | [16, 30] | [[2, 1, 2], [1, 1, 2]] | [4, 3] | [1, 1, 1, 1, 3] |
| 1 | 29 | blocked | 1 | [0, 3] | [[3, 2, 4], [4, 2, 4]] | [3, 5] | [4, 4, 3, 4, 0] |
| 1 | 43 | blocked | 1 | [0, 3] | [[3, 2, 4], [4, 2, 4]] | [3, 5] | [1, 0, 6, 1, 4] |
| 2 | 17 | reuse | 1 | [1, 32] | [[6, 1, 3], [1, 1, 3]] | [0, 6] | [0, 0, 1, 6, 0] |
| 2 | 29 | reuse | 1 | [9, 16] | [[1, 6, 6], [4, 6, 6]] | [0, 4] | [4, 1, 2, 1, 2] |
| 2 | 43 | reuse | 1 | [16, 34] | [[4, 6, 6], [6, 6, 6]] | [4, 2] | [1, 1, 3, 1, 6] |
| 2 | 17 | ordinary | 1 | [1, 32] | [[6, 1, 3], [1, 1, 3]] | [0, 6] | [0, 0, 1, 6, 4] |
| 2 | 29 | ordinary | 1 | [7, 28] | [[1, 2, 1], [3, 2, 1]] | [3, 5] | [1, 4, 3, 1, 2] |
| 2 | 43 | ordinary | 1 | [16, 34] | [[4, 6, 6], [6, 6, 6]] | [4, 2] | [1, 1, 3, 1, 5] |
| 2 | 17 | blocked | 1 | [1, 32] | [[6, 1, 3], [1, 1, 3]] | [0, 6] | [0, 0, 1, 6, 0] |
| 2 | 29 | blocked | 1 | [7, 28] | [[1, 2, 1], [3, 2, 1]] | [3, 5] | [1, 4, 3, 1, 4] |
| 2 | 43 | blocked | 1 | [16, 34] | [[4, 6, 6], [6, 6, 6]] | [4, 2] | [1, 1, 3, 1, 6] |

## Source quantizer concentration

For each frozen model and its seeded initialization, evaluate the same seven unique unlabeled source patches selected by raw pixels. No private factor labels are used for this calculation. The softmax is the temperature-one surrogate used in backward; its peak is not a calibrated probability that a primitive meaning is correct. Centered logit norms remove the irrelevant common offset.

Very concentrated softmax values are consistent with small straight-through surrogate gradients. These read-only statistics do not establish saturation as the sole cause of the failed training; no temperature or optimization intervention was run.

| Renderer | Seed | Condition | Initial peak median | Final peak median | Initial entropy median nats | Final entropy median nats | Initial centered norm median | Final centered norm median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 17 | reuse | 0.279064 | 0.999999881 | 1.82 | 2.32e-06 | 1.505 | 19.170 |
| 0 | 29 | reuse | 0.261479 | 1.000000000 | 1.82 | 1.24e-06 | 1.434 | 18.454 |
| 0 | 43 | reuse | 0.220101 | 1.000000000 | 1.9 | 1.59e-06 | 0.799 | 17.828 |
| 0 | 17 | ordinary | 0.279064 | 0.999999881 | 1.82 | 2.19e-06 | 1.505 | 19.172 |
| 0 | 29 | ordinary | 0.261479 | 0.999999523 | 1.82 | 8.19e-06 | 1.434 | 49.378 |
| 0 | 43 | ordinary | 0.220101 | 0.999999404 | 1.9 | 1.03e-05 | 0.799 | 16.623 |
| 0 | 17 | blocked | 0.279064 | 0.999999762 | 1.82 | 3.88e-06 | 1.505 | 18.900 |
| 0 | 29 | blocked | 0.261479 | 1.000000000 | 1.82 | 4.43e-08 | 1.434 | 22.728 |
| 0 | 43 | blocked | 0.220101 | 0.999999642 | 1.9 | 5.68e-06 | 0.799 | 18.932 |
| 1 | 17 | reuse | 0.256358 | 0.999999881 | 1.8 | 2.25e-06 | 1.370 | 19.337 |
| 1 | 29 | reuse | 0.289994 | 1.000000000 | 1.81 | 1.1e-06 | 1.400 | 19.163 |
| 1 | 43 | reuse | 0.226678 | 1.000000000 | 1.91 | 6.64e-07 | 0.808 | 17.984 |
| 1 | 17 | ordinary | 0.256358 | 0.999999881 | 1.8 | 2.04e-06 | 1.370 | 19.275 |
| 1 | 29 | ordinary | 0.289994 | 1.000000000 | 1.81 | 9.74e-07 | 1.400 | 19.323 |
| 1 | 43 | ordinary | 0.226678 | 1.000000000 | 1.91 | 6.2e-07 | 0.808 | 18.000 |
| 1 | 17 | blocked | 0.256358 | 0.999999762 | 1.8 | 3.66e-06 | 1.370 | 19.007 |
| 1 | 29 | blocked | 0.289994 | 0.999999881 | 1.81 | 2.06e-06 | 1.400 | 18.666 |
| 1 | 43 | blocked | 0.226678 | 1.000000000 | 1.91 | 8.9e-07 | 0.808 | 17.926 |
| 2 | 17 | reuse | 0.270842 | 0.999999166 | 1.83 | 1.3e-05 | 1.276 | 17.656 |
| 2 | 29 | reuse | 0.298509 | 0.999988437 | 1.8 | 0.000148 | 1.549 | 15.753 |
| 2 | 43 | reuse | 0.235180 | 0.999999881 | 1.88 | 1.99e-06 | 0.863 | 19.815 |
| 2 | 17 | ordinary | 0.270842 | 0.999999166 | 1.83 | 1.4e-05 | 1.276 | 17.188 |
| 2 | 29 | ordinary | 0.298509 | 0.999999523 | 1.8 | 8.53e-06 | 1.549 | 18.813 |
| 2 | 43 | ordinary | 0.235180 | 1.000000000 | 1.88 | 1.67e-06 | 0.863 | 19.907 |
| 2 | 17 | blocked | 0.270842 | 0.999998689 | 1.83 | 2.14e-05 | 1.276 | 16.839 |
| 2 | 29 | blocked | 0.298509 | 0.999998927 | 1.8 | 1.62e-05 | 1.549 | 17.647 |
| 2 | 43 | blocked | 0.235180 | 0.999999762 | 1.88 | 3.56e-06 | 0.863 | 19.468 |

## Effect on the actual trained visual parameters

The transfer and gradient-blocked conditions share initialization, source data, configuration, warmup and batch schedule. Their final data RNG states are checked equal. Their intended training difference is the reuse-gradient path into the visual reader. The final frozen checkpoint differences below supplement the one-step gradient audit with evidence from the actual full training trajectories. Parameter differences do not establish compositional representations.

| Renderer | Seed | Conv1 weight delta | Conv1 bias delta | Conv2 weight delta | Conv2 bias delta | Output weight delta | Output bias delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 0.0022658 | 0.00073472 | 0.0135312 | 0.000725063 | 0.557781 | 1.0666e-05 |
| 0 | 29 | 0.200941 | 0.0799312 | 0.678426 | 0.042083 | 1.65345 | 0.0041208 |
| 0 | 43 | 0.252207 | 0.0661415 | 0.676561 | 0.0304911 | 1.17907 | 0.00783842 |
| 1 | 17 | 0.00352979 | 0.00124564 | 0.0378014 | 0.000975998 | 0.815056 | 6.25716e-05 |
| 1 | 29 | 0.00311146 | 0.000984805 | 0.0297229 | 0.000727543 | 0.281006 | 3.59623e-06 |
| 1 | 43 | 0.0104009 | 0.00305891 | 0.290607 | 0.00164197 | 1.0493 | 5.48679e-05 |
| 2 | 17 | 0.0123016 | 0.00314486 | 0.0997888 | 0.0019258 | 1.6063 | 7.76729e-05 |
| 2 | 29 | 0.361104 | 0.118588 | 1.17402 | 0.0850795 | 3.78019 | 0.0144 |
| 2 | 43 | 0.00258198 | 0.000773398 | 0.031395 | 0.00139794 | 0.4531 | 1.10073e-05 |

## Before the final source fitting phase

The retained step-4,000 checkpoint is queried only on the same seven unlabeled source prototypes. No target evaluation, new calibration or checkpoint selection is performed. A prototype collision at step 4,000 shows that the final 250 ordinary updates were not the sole origin of missing primitive distinctions; it does not locate the earlier cause.

| Renderer | Seed | Condition | Initial used IDs | Step 4000 used IDs | Step 4250 used IDs | Source prototype IDs unchanged in final phase |
|---|---:|---|---:|---:|---:|---|
| 0 | 17 | reuse | 3/7 | 4/7 | 4/7 | True |
| 0 | 29 | reuse | 2/7 | 3/7 | 3/7 | True |
| 0 | 43 | reuse | 2/7 | 3/7 | 3/7 | True |
| 0 | 17 | ordinary | 3/7 | 4/7 | 4/7 | True |
| 0 | 29 | ordinary | 2/7 | 3/7 | 3/7 | True |
| 0 | 43 | ordinary | 2/7 | 3/7 | 3/7 | True |
| 0 | 17 | blocked | 3/7 | 4/7 | 4/7 | True |
| 0 | 29 | blocked | 2/7 | 3/7 | 3/7 | True |
| 0 | 43 | blocked | 2/7 | 3/7 | 3/7 | True |
| 1 | 17 | reuse | 2/7 | 5/7 | 5/7 | True |
| 1 | 29 | reuse | 2/7 | 2/7 | 2/7 | True |
| 1 | 43 | reuse | 2/7 | 4/7 | 4/7 | True |
| 1 | 17 | ordinary | 2/7 | 5/7 | 5/7 | True |
| 1 | 29 | ordinary | 2/7 | 2/7 | 2/7 | True |
| 1 | 43 | ordinary | 2/7 | 4/7 | 4/7 | True |
| 1 | 17 | blocked | 2/7 | 5/7 | 5/7 | True |
| 1 | 29 | blocked | 2/7 | 2/7 | 2/7 | True |
| 1 | 43 | blocked | 2/7 | 4/7 | 4/7 | True |
| 2 | 17 | reuse | 2/7 | 4/7 | 4/7 | True |
| 2 | 29 | reuse | 3/7 | 3/7 | 3/7 | False |
| 2 | 43 | reuse | 3/7 | 4/7 | 4/7 | True |
| 2 | 17 | ordinary | 2/7 | 4/7 | 4/7 | True |
| 2 | 29 | ordinary | 3/7 | 3/7 | 3/7 | True |
| 2 | 43 | ordinary | 3/7 | 4/7 | 4/7 | True |
| 2 | 17 | blocked | 2/7 | 4/7 | 4/7 | True |
| 2 | 29 | blocked | 3/7 | 3/7 | 3/7 | True |
| 2 | 43 | blocked | 3/7 | 4/7 | 4/7 | True |
