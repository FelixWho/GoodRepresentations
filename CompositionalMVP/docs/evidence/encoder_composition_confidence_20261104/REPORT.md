# Confidence control experiment results

Confidence control was tested in all nine matched runs with the original reuse objective. Primitive recovery improved in 8 pairs and worsened in 1. The controlled runs pass the complete reusable-composition criterion in 0 of nine cases; the originals pass in 0 of nine.

| Measure | Original training | Confidence controlled |
|---|---:|---:|
| Source primitive codes used | 4/7 | 5/7 |
| Primitive recovery on source images | 57.1% | 71.4% |
| Primitive recovery under fresh noise in unseen compositions | 57.1% | 71.4% |
| Source outcome accuracy | 24.3% | 30.6% |
| Unseen compound meanings at 3–5 leaves | 19.5% | 23.1% |
| Compound meanings at 6–8 leaves | 19.0% | 22.3% |
| Minimum correct operation-table rows | 8/49 | 9/49 |
| Transferred compound state at its new parent | 14.5% | 15.8% |
| Transferred compound state at the root | 14.1% | 15.2% |
| Runs passing every composition test | 0/9 | 0/9 |

Values are medians across the nine runs. Each primitive recovery score uses a bijection fitted to source leaves only and then frozen for target grading. Compound tests retain the original common mapping across primitive and compound states. Improved primitive recovery is not substituted for compound semantics or donor transfer.

Perfect primitive recovery under target noise occurs in 0/9 controlled runs, versus 0/9 originals. Source prototype count alone does not establish invariance under image noise.

![Paired primitive recovery and composition results](comparison.png)

Each line connects one matched renderer and initialization. Dark bars mark medians.

## The confidence intervention worked

The maximum recorded effective softmax peak is 0.591084, below the fixed bound of approximately 0.5911. This is the softmax used to train the discrete leaf choices, not calibrated certainty that a semantic value is correct. At the last reuse-stage audit, the median full visual gradient norm is 0.00479, compared with 2e-07 originally. The median paired gradient ratio is 23988. All runtime blocked-gradient checks remain part of the frozen grading.

Every forward call during training and grading verifies that normalization preserves the code selected from the raw scores. The first-order and second-order normalization checks pass. Six preflight comparisons at initial and saturated weights preserve ordinary loss, reuse loss, and adapted tables exactly. Reuse-only updates reach every visual block, the blocked counterpart moves none, and a support-only higher-order test reaches every visual block.

## What was changed and held fixed

The seven leaf scores are centered and their Euclidean norm is capped at 2 before the original hard choice. Gradients pass through this normalization. The radius was fixed before training, using the earlier observed initialization scale; there was no parameter search. The cap is active from initialization through warmup, reuse training, and final source fitting. Compound tables retain their original gradient rule.

The ordinary-plus-reuse loss, source images, initial weights, augmentation RNG, batching, optimizer, clipping, and 1,000/3,000/250 update budgets are unchanged. Each run makes 1,104,000 image presentations. All nine final checkpoints match the corresponding original configuration, initialization digest, source-data hash, and final data RNG state. Final checkpoints are selected by the fixed budget. Target data never enters training.

This comparison tests confidence control within the existing reuse objective. It does not compare corrected reuse against corrected ordinary prediction, and cannot establish an incremental benefit attributable to reuse itself.

## Individual paired results

| Renderer | Seed | Primitive recovery original → controlled | Unseen compound accuracy original → controlled | Controlled composition pass |
|---|---:|---:|---:|---|
| 0 | 17 | 57.1% → 85.7% | 16.9% → 24.2% | No |
| 0 | 29 | 42.9% → 71.4% | 25.4% → 27.1% | No |
| 0 | 43 | 42.9% → 85.4% | 18.5% → 17.6% | No |
| 1 | 17 | 71.4% → 57.1% | 22.9% → 23.1% | No |
| 1 | 29 | 28.6% → 67.2% | 13.5% → 30.5% | No |
| 1 | 43 | 57.1% → 71.4% | 18.1% → 18.2% | No |
| 2 | 17 | 57.1% → 71.4% | 19.5% → 22.1% | No |
| 2 | 29 | 42.9% → 71.4% | 25.0% → 43.2% | No |
| 2 | 43 | 57.1% → 71.4% | 21.6% → 19.2% | No |

## Composition test failures

| Test family | Original runs passing | Controlled runs passing |
|---|---:|---:|
| semantics | 0/9 | 0/9 |
| tables | 0/9 | 0/9 |
| donors | 0/9 | 0/9 |
| necessity | 0/9 | 1/9 |
| root_naming | 1/9 | 0/9 |

The meaning, table, donor, and necessity gates must be assessed separately from naming and bookkeeping gates. A failed common naming permutation alone is not evidence that all kinds of composition are absent.

## Verification and limits

The existing independently written auditor was rerun by the primary agent on all nine completed controlled models. It rechecks source calibration, semantic counts, tables, donor cases, necessity, frozen inference, training budgets, and numerical audit records. This was not a new independent-agent review. All stored source hashes and output identities are checked.

The confidence control improved primitive recovery in 8/9 pairs, supporting saturation as a contributing optimization problem. Yet 9/9 controlled runs still fail the complete composition criterion, and 9/9 still have imperfect primitive recovery under target noise. This intervention is insufficient at the tested budget. The result does not prove that the objective lacks compositional solutions, or settle what it could learn after successful source optimization.

[Fixed protocol](PROTOCOL.md) · [Complete paired results](../../../results/encoder_composition_confidence_20261104/summary.json) · [Postrun audit](../../../results/encoder_composition_confidence_20261104/postrun_audit.json) · [Preflight](../../../results/encoder_composition_confidence_20261104/preflight.json) · [Campaign identity](../../../results/encoder_composition_confidence_20261104/manifest.json)
