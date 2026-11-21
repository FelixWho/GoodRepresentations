# Independent runtime audit of prepared data and encoder gradients

The prepared inputs and the first completed paired source-training runs pass the read-only audit. No private grading files were opened and no learner code was changed. This is an implementation/runtime check, not a scientific success claim.

The approved proposal, implementation notes, acceptance snapshot, all eight learner source snapshots, and all 30 upstream source files match their recorded hashes.

| Dataset | Pixel-only width at all scales | Public image rows | Duplicate image rows | Target tasks |
|---|---:|---:|---:|---:|
| world_0 | 3 | 54,272 | 0 | 2 |
| world_1 | 4 | 72,704 | 0 | 20 |
| world_2 | 5 | 84,992 | 0 | 32 |

Public arrays have exactly the prescribed split counts and shapes. Public archives contain no factor, mask, program, binding, latent, or coefficient arrays. The duplicate check hashes complete image bytes across all public image arrays in each dataset; no images repeat across source, target, calibration, validation, or other public splits.

For world 0, seed 0, all four primary arms finish at the fixed 8,000 source updates, retain the shared warm-up output calibration, and save 1,000 early plus 1,000 late gradient measurements. Their source outcome mean and scale match the pooled public source-training outcomes.

| Arm | Early median task to base gradient ratio | Late median ratio | Task gradients in all layers |
|---|---:|---:|---|
| image_only | 0.000000 | 0.000000 | Exactly zero in every record |
| independent | 0.428087 | 0.390590 | Finite and nonzero in every record |
| quadratic | 0.112310 | 0.062333 | Finite and nonzero in every record |
| reuse | 0.307227 | 0.221114 | Finite and nonzero in every record |

The real reuse run therefore supplies task gradients throughout the encoder during full source training. All six encoder parameter tensors change from the warm-up checkpoint. Those parameter changes reflect both losses; the separately logged task gradients establish that the reuse path is active. The blocked-gradient counterpart has exactly zero task gradient throughout.

Exact file hashes, per-layer ranges, outcome units, array shapes, and measured parameter changes are retained in `runtime_audit.json`. Remaining source runs and independent prediction/gate replay are outside this first audit and will be checked after the main artifacts freeze.

Approved proposal SHA-256: `071cbd71392650f4dc130318b179945bae8a42e82cda3c24ccbe2a0b8e4a9ef6`.
Audit timestamp: 2026-11-03T17:00:53Z.
