# Matryoshka composition experiment report

Status: in progress. Run checkpoints 1/180; evaluation 0/180. The inventory includes untrained random references.

The encoder receives complete observations. Matryoshka prefixes, shared combining cells, five seeds, fixed training budgets, independent-source code combinations and actual-consumer tests follow the approved proposal. Ground-truth attributes are used only by the frozen evaluator.

A composition pass requires the complete full-width protocol. Secondary short-prefix and noise-shift curves assess native representations only. Lower reconstruction error or primitive recovery alone is not a composition pass.

| Family | Condition | Evaluated | Composition passes | Reconstruction / constant | Primitive NMSE | Compound NMSE | Consumed native error | Consumed recombined error | Transfer NMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|

Table entries are medians across available seeds of equally averaged metric means. The complete pass uses every preregistered gate and confidence bound, not these summaries. Direct embeddings have no native composition interface.

## Paired Matryoshka comparisons

Five paired seeds are not yet available; no aggregate benefit claim is made.

Equal-update and estimated-FLOP-matched comparisons are separate. A gain only at equal updates is not a compute-independent benefit. Positive findings apply only to the tested simulated observations, without causal identification or a guarantee for natural images.

## Training cost

Median recorded training seconds per completed run are listed below. Full-compute runs include their reused full-only training history; summing both columns would double-count that shared execution.

- mixed_image / nested: 813.2 seconds.

## Reproducibility

- [Immutable manifest](manifest.json)
- [Independent audit admission](../../../results/matryoshka_20261104/audit_acceptance.json)
- [Timing profile](../../../results/matryoshka_20261104/profile.json)
- [Machine-readable summary](../../../results/matryoshka_20261104/summary.json)
- Run directories contain final checkpoints, individual training logs, source-fitted probes, mapping search records, per-configuration errors, and evaluation coverage.
