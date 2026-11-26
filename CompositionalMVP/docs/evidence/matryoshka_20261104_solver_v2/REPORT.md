# Matryoshka composition experiment report

Status: in progress. Run checkpoints 56/180; evaluation 56/180. The inventory includes untrained random references.

The encoder receives complete observations. Matryoshka prefixes, shared combining cells, five seeds, fixed training budgets, independent-source code combinations and actual-consumer tests follow the approved proposal. Ground-truth attributes are used only by the frozen evaluator.

A composition pass requires the complete full-width protocol. Secondary short-prefix and noise-shift curves assess native representations only. Lower reconstruction error or primitive recovery alone is not a composition pass.

| Family | Condition | Evaluated | Composition passes | Reconstruction / constant | Primitive NMSE | Compound NMSE | Consumed native error | Consumed recombined error | Transfer NMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed_image | nested | 5/5 | 0/5 | 0.2564 / 0.9526 | 0.3556 | 0.4383 | 0.8172 | 1.0000 | 1.0789 |
| mixed_image | full | 5/5 | 0/5 | 0.0461 / 0.9526 | 0.0278 | 0.0134 | 0.7874 | 1.0000 | 1.2148 |
| mixed_image | full_compute | 5/5 | 0/5 | 0.0457 / 0.9526 | 0.0230 | 0.0119 | 0.7770 | 1.0000 | 1.1770 |
| mixed_image | additive | 5/5 | 0/5 | 0.0463 / 0.9526 | 0.0198 | 0.0514 | 1.0000 | 1.0000 | 1.5026 |
| mixed_image | untied_width | 5/5 | 0/5 | 0.0835 / 0.9526 | 0.2756 | 0.3852 | 1.0000 | 1.0000 | 1.2031 |
| mixed_image | untied_params | 5/5 | 0/5 | 0.0535 / 0.9526 | 0.0352 | 0.0458 | 0.9995 | 1.0000 | 1.4713 |
| mixed_image | direct | 5/5 | N/A | 0.0435 / 0.9526 | 0.0020 | 0.0020 | N/A | N/A | N/A |
| mixed_image | one_child | 5/5 | 0/5 | 0.0651 / 0.9526 | 0.1982 | 0.1505 | 1.0000 | 1.0000 | 1.9494 |
| mixed_image | random | 5/5 | 0/5 | 0.9582 / 0.9526 | 0.5919 | 0.8191 | 1.0000 | 1.0000 | 1.0237 |
| objects_image | nested | 2/5 | 0/2 | 0.1154 / 0.8321 | 0.1173 | 0.1472 | 0.8764 | 0.9999 | 1.4180 |
| objects_image | full | 2/5 | 0/2 | 0.0292 / 0.8321 | 0.0903 | 0.0396 | 0.9903 | 1.0000 | 1.4587 |
| objects_image | full_compute | 1/5 | 0/1 | 0.0292 / 0.8321 | 0.1037 | 0.0349 | 0.9889 | 1.0000 | 1.4696 |
| objects_image | additive | 1/5 | 0/1 | 0.0316 / 0.8321 | 0.1125 | 0.0778 | 1.0000 | 1.0000 | 1.4961 |
| objects_image | untied_width | 1/5 | 0/1 | 0.0379 / 0.8321 | 0.0376 | 0.1438 | 1.0653 | 1.0000 | 1.7470 |
| objects_image | untied_params | 1/5 | 0/1 | 0.0327 / 0.8321 | 0.0776 | 0.0827 | 0.9977 | 1.0000 | 1.5661 |
| objects_image | direct | 1/5 | N/A | 0.0271 / 0.8321 | 0.0152 | 0.0163 | N/A | N/A | N/A |
| objects_image | one_child | 1/5 | 0/1 | 0.1501 / 0.8321 | 0.7856 | 0.1075 | 1.0000 | 1.0000 | 1.8057 |
| objects_image | random | 1/5 | 0/1 | 0.8376 / 0.8321 | 0.8630 | 0.7526 | 1.0000 | 1.0000 | 1.0038 |

Table entries are medians across available seeds of equally averaged metric means. The complete pass uses every preregistered gate and confidence bound, not these summaries. Direct embeddings have no native composition interface.

## Paired Matryoshka comparisons

- mixed_image/full: mean error improvement -0.0113, paired 95% interval [-0.1044, 0.0819]; improvement criterion not met. Nested composition passes 0/5; control 0/5.
- mixed_image/full_compute: mean error improvement -0.0174, paired 95% interval [-0.1074, 0.0727]; improvement criterion not met. Nested composition passes 0/5; control 0/5.

Equal-update and estimated-FLOP-matched comparisons are separate. A gain only at equal updates is not a compute-independent benefit. Positive findings apply only to the tested simulated observations, without causal identification or a guarantee for natural images.

## Training cost

Median recorded training seconds per completed run are listed below. Full-compute runs include their reused full-only training history; summing both columns would double-count that shared execution.

- mixed_image / nested: 813.2 seconds.
- mixed_image / full: 860.4 seconds.
- mixed_image / full_compute: 897.6 seconds.
- mixed_image / additive: 1004.4 seconds.
- mixed_image / untied_width: 1501.8 seconds.
- mixed_image / untied_params: 1090.9 seconds.
- mixed_image / direct: 700.0 seconds.
- mixed_image / one_child: 750.6 seconds.
- mixed_image / random: 0.0 seconds.
- objects_image / nested: 758.2 seconds.
- objects_image / full: 859.0 seconds.
- objects_image / full_compute: 895.2 seconds.
- objects_image / additive: 1002.6 seconds.
- objects_image / untied_width: 1141.1 seconds.
- objects_image / untied_params: 907.6 seconds.
- objects_image / direct: 800.2 seconds.
- objects_image / one_child: 750.0 seconds.
- objects_image / random: 0.0 seconds.

## Reproducibility

- [Immutable manifest](manifest.json)
- [Independent audit admission](../../../results/matryoshka_20261104_solver_v2/audit_acceptance.json)
- [Timing profile](../../../results/matryoshka_20261104_solver_v2/profile.json)
- [Machine-readable summary](../../../results/matryoshka_20261104_solver_v2/summary.json)
- Run directories contain final checkpoints, individual training logs, source-fitted probes, mapping search records, per-configuration errors, and evaluation coverage.
