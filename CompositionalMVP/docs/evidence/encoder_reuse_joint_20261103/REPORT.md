# Does reuse training improve the image encoder

The approved experiment trained the whole-image encoder through the reuse loss. The independent implementation review verified the actual optimizer path before full training. All three datasets and all three paired seeds are retained.

**The direct-code comparison and the post-DSReg primary comparison answer different questions.** In the prespecified secondary comparison before DSReg, shared reuse reaches cubic NMSE 0.05421 versus 0.99566 for ordinary prediction. Raw coordinate factor recovery is \(R^2=0.99353\) versus 0.58837. After identical DSReg processing, ordinary prediction scores 0.04785 versus 0.05287 for shared reuse. This shows direct coordinate usability, while the primary test does not establish an added performance benefit over ordinary training plus DSReg. The primary decision below keeps its original criteria; the secondary result is not a replacement endpoint.

**Full prespecified positive result: not established.** The primary encoder comparison did not pass the required margins against all three controls.

![Results](summary.png)

## Primary encoder comparison

Each encoder is frozen after its final source-training update. Its original head is discarded; the same fresh shared-mechanism readout is fitted in its post-DSReg basis. New cubic computations are absent from source tasks. The table averages task errors within each dataset and then weights the three datasets equally.

| Encoder training | Cubic query NMSE | Factor test \(R^2\), mean | Worst factor |
|---|---:|---:|---:|
| Image only | 0.20970 | 0.96894 | 0.92776 |
| Independent mechanisms | 0.13778 | 0.97261 | 0.85331 |
| Ordinary quadratic prediction | 0.04785 | 0.99392 | 0.98461 |
| Shared reuse | 0.05287 | 0.99398 | 0.98710 |
| Common warm-up | 0.65237 | 0.81164 | 0.66204 |

NMSE is MSE divided by query outcome variance; lower is better. The accuracy criterion is 0.05. Factor scores use grading-only training labels to fix matching and affine calibration, then evaluate separate test images. Neither those labels nor these target scores select a model.

| Control | Absolute NMSE reduction from reuse | Relative reduction | Prespecified comparison |
|---|---:|---:|---|
| Image only | 0.15683 | 74.8% | Pass |
| Independent mechanisms | 0.08491 | 61.6% | Pass |
| Ordinary quadratic prediction | -0.00502 | -10.5% | Fail |

The improvement rule requires at least 0.02 absolute and 20% relative reduction, the same direction in every dataset, and at least two favorable paired seeds per dataset. A separate same-seed conjunction prevents different successful runs from satisfying the encoder and actual-library accuracy requirements.

## Effect of the representation basis

These are prespecified secondary comparisons using the same fresh readout. Standardizing coordinates changes units; whitening can mix their axes. An improvement only after DSReg supports the combined pipeline, not direct axis discovery from the reuse loss alone.

| Encoder training | Standardized axes NMSE | Whitened mixture NMSE | DSReg axes NMSE |
|---|---:|---:|---:|
| Image only | 1.06286 | 1.06185 | 0.20970 |
| Independent mechanisms | 0.37509 | 0.46032 | 0.13778 |
| Ordinary quadratic prediction | 0.99566 | 1.11355 | 0.04785 |
| Shared reuse | 0.05421 | 0.05163 | 0.05287 |
| Common warm-up | 1.04409 | 1.04174 | 0.65237 |

## Actual reuse and readout validity

| Dataset | Estimated width | Primary reuse NMSE | Actual trained-library NMSE | Support-only scratch NMSE | True-factor diagnostic NMSE | Diagnostic valid |
|---|---:|---:|---:|---:|---:|---|
| world_0 | 3 | 0.05133 | 0.06201 | 0.05136 | 0.000594 | Yes |
| world_1 | 4 | 0.05513 | 0.06832 | 0.06027 | 0.000243 | Yes |
| world_2 | 5 | 0.05215 | 0.06643 | 0.06486 | 0.000373 | Yes |

The actual-library column retains the treatment’s jointly trained mechanisms and original coordinate system. Target support chooses a program only. The supplied-factor column is a separate post-freeze diagnostic with the same learner budget; it is not image-based success. The scratch control fits mechanism weights using target support only. Its update/restart budget matches the source probe, while its label experience and FLOPs differ. Verified use of frozen bodies does not by itself establish a sample-efficiency advantage over scratch.

At 128 support examples, 45 of 45 cubic cases reuse the same body twice on the correct physical factor triple and with the correct sign; 45 use a body that meets the fixed product-like coefficient criterion. Mean actual-library NMSE is 0.06559. Removing the used body and rerouting raises mean error to 1.03028. The necessity and accuracy checks remain separate: useful reuse does not excuse missing the 0.05 prediction-error target.

### Smaller support budget

| Dataset | Common DSReg readout NMSE at 32 | Original frozen library NMSE at 32 | Support-only scratch NMSE at 32 |
|---|---:|---:|---:|
| world_0 | 0.05006 | 0.06107 | 0.05316 |
| world_1 | 0.05474 | 0.06886 | 0.07312 |
| world_2 | 0.05209 | 0.06609 | 0.08283 |

## Prespecified checks

| Requirement | Outcome |
|---|---|
| encoder contrasts | Fail |
| encoder accuracy | Fail |
| improves warmup | Pass |
| physical variables | Pass |
| dimension discovery | Pass |
| actual library accuracy | Fail |
| same run conjunction | Fail |
| necessity | Pass |
| shortcut margin | Pass |
| small noise robustness | Pass |
| positive probe valid | Pass |

Complete per-task traces, support/query indices, body-removal and coordinate-deletion controls, affine/spline/linear/one-call competitors, noise response, factor matching, and source optimization/gradient diagnostics are in [grading.json](../../../results/encoder_reuse_joint_20261103/grading.json). A factor score alone never establishes reuse.

## Source optimization and actual encoder gradients

| Dataset | Reuse source validation NMSE | Still improving seeds | Median task to image gradient ratio initially | Ratio finally |
|---|---:|---:|---:|---:|
| world_0 | 0.00815 | 1/3 | 0.3395 | 0.2234 |
| world_1 | 0.01297 | 0/3 | 0.4860 | 0.2657 |
| world_2 | 0.01604 | 2/3 | 0.5680 | 0.2873 |

These gradients are measured before clipping in the real source-stage runs. The first and last 1,000 updates are recorded by layer. The independent pre-run tests also isolated the reuse loss with the image loss set to zero and verified actual weight changes in every encoder layer, with none in the detached control. A declining validation curve does not prove convergence; no extra training was added based on these curves.

## What was held fixed

The common warm-up is 2,000 paired-image updates. Each source condition then receives 8,000 updates with the same image and source-example streams. Encoders are selected at the fixed final update. Fresh readouts use 600 updates and three restarts, selected only on source validation. All main predictions are frozen and hashed before private grading or the true-factor diagnostic.

The encoder receives complete images, no factor values, masks, assignments, formulas, or true count. Its width is estimated from training pixels. Source outcomes supervise the task loss. There is no next-step prediction or controlled world intervention. The models have two binary bilinear mechanisms with fixed units; this is a supplied arithmetic class, not arbitrary operator or causal discovery.

The datasets are three favorable synthetic texture renderers with independently varying Gaussian factors. Perception covers the same full state law; withheld targets are new computations and bindings, not unseen visual layouts. Three datasets do not establish broad population generality. DSReg’s conditional theorem is not assumed to survive the auxiliary encoder objective.

Encoder capacity, update counts, and observed labels are controlled. Head parameter counts and arithmetic work differ; the saved training files contain CPU/wall time and explicitly scoped FLOP estimates. No equal-FLOP claim is made. No failed seed is dropped.

## Audit and artifacts

- [Approved proposal](approved_proposal.md) and [pre-run implementation details](implementation_notes.md).
- [Independent code audit](ENCODER_REUSE_IMPLEMENTATION_AUDIT.md) and [acceptance with actual gradient evidence](../../../results/encoder_reuse_joint_20261103/encoder_reuse_implementation_acceptance.json).
- [Read-only data and real training-gradient audit](runtime_audit.md).
- [Independent replay and scientific-gate audit](postrun_audit.md).
- [Pinned manifest](../../../results/encoder_reuse_joint_20261103/manifest.json), [main freeze record](../../../results/encoder_reuse_joint_20261103/main_frozen.json), [full grading](../../../results/encoder_reuse_joint_20261103/grading.json), and [paired primary results](../../../results/encoder_reuse_joint_20261103/primary_results.csv).
- Every world directory contains the public/private data separately, final encoder/head checkpoints, warm-up reference, code bases, transformations, predictions, scratch checkpoints, and the separate oracle diagnostic.
