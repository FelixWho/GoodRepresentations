# Independent postrun audit

**PASSED. All 27 completed runs match the approved implementation and their archived results.**

Every deployed final checkpoint has 4,250 updates; the retained pre-final checkpoints have 4,000. Replayed 8,718,516 internal integer body transitions, using 10,644,750 archived leaf IDs as inputs. This checks the complete saved hierarchies; it does not mean their CNN features were recomputed.

Separately re-encoded 1,620 whole images (60 per run) through the frozen pixel parser, CNN and shared bodies, comparing every sampled node code with the archive. Independently replayed all 677,376 donor cases, including parent and propagated-root predictions and independent oracle answers.

Source-only global code calibration and operator alignment, all semantic counters and gates, both complete operation tables, source-selected necessity/eligible classes, runtime detach/update records, source/data/code/checkpoint identities and frozen-model hashes agree. All nine paired initializations and final data RNG states agree across methods; the paired summary and objective-benefit decision were independently recomputed.

## Scientific gates

| Training | Passing runs | Semantic family | Both operation tables | Donor family | Necessity family | Root naming |
|---|---:|---:|---:|---:|---:|---:|
| reuse | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | 1/9 |
| ordinary | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | 1/9 |
| blocked | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 | 1/9 |

The machine-readable audit retains every semantic subgate, size-specific compound/root score, donor score range and operation-table score. A root-naming failure or insufficient robust-run frequency is not substituted for reviewing those scores. Replay success does not imply scientific success.

## Source information-loss diagnostics

The separate [posthoc source diagnostics](posthoc_source_diagnostics.md) use frozen source observations, exposed codes and local CNN logits only. The additional leaf-only permutation never replaces the primary single global mapping. Missing collision witnesses are allowed and are not audit failures.

- reuse: 9/9 runs have two existing source images with the same complete exposed code hierarchy but different public outcomes. Median distinct leaf states: 4/7; source leaf-only recovery: 0.571; source root accuracy: 0.243.
- ordinary: 9/9 runs have two existing source images with the same complete exposed code hierarchy but different public outcomes. Median distinct leaf states: 4/7; source leaf-only recovery: 0.571; source root accuracy: 0.243.
- blocked: 9/9 runs have two existing source images with the same complete exposed code hierarchy but different public outcomes. Median distinct leaf states: 4/7; source leaf-only recovery: 0.571; source root accuracy: 0.245.

When such a pair exists, no deterministic readout of that complete representation can answer both images correctly. This certifies information loss in the exposed hard states, not necessarily in the CNN’s unexposed continuous activations. It identifies a source-learning failure; it does not establish that the general objective is impossible or that additional optimization could never work.

In 9/9 matched transfer-versus-blocked pairs, all six visual parameter blocks differ after the actual full training. Initial states, configuration, source identities and final data RNG states match. These parameter trajectories supplement the fresh-Adam gradient-path test; they do not establish compositional representations.

Initial/final surrogate softmax concentration and centered logit norms are recorded for seven unique unlabeled source patches per run. Strong concentration is consistent with small surrogate gradients, but no intervention established it as the sole cause of failure.

The retained step-4,000 source-prototype check already has fewer than seven distinct hard IDs in 27/27 runs. The prototype code map is unchanged during the final 250 updates in 26/27. This source-only check does not evaluate pre-final targets or select a different checkpoint.

[Existing-source illustration](source_collision.png) · [Exact source-pair metadata](../../../results/encoder_composition_20261103/source_collision_figure.json) · [Full audit](../../../results/encoder_composition_20261103/postrun_audit.json) · [Independent scripts](../../../results/encoder_composition_20261103/audit_sources)

## Audit provenance

The five accepted scientific source files and the implementation-acceptance JSON were not changed during the campaign. One independent checker comparison was corrected to normalize tuple/list serialization between PyTorch checkpoints and JSON manifests; that changed no model, prediction, gate or experiment source. All final comparisons passed.

The controlled visual grammar, local pixel parser and seven-state/two-body budget remain supplied assumptions. Audit acceptance is not evidence for arbitrary mechanism discovery or a general JEPA regularizer.
