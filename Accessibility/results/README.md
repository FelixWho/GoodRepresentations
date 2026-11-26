# Local Accessibility outputs

Every generated artifact in this directory is ignored by Git except this guide.
Code, configs, concise reports, and supplied references remain versionable.

| Run | Role |
|---|---|
| `parallel_tracks_v1/` | Completed D1–D5 campaign; reports and synthesis |
| `reuse_confirmation_v1/` | Completed A/B/C confirmation; frozen inputs reused by later tracks |
| `datasets/` | Downloaded Shapes3D data and prepared cache |
| `weight_sweep_v1/`, `next_campaign_v1/`, `reusable_pilot_v1/` | Earlier reuse and regularization studies |
| `order_confirm/`, `interactions_4660932/`, `validation_4653057/` | Order, interaction-head, and recovery validation studies |
| `nonlinear_4650609/`, `followup_4650252/`, `slurm_4647432/` | Initial nonlinear, audit, and objective campaigns |
| `*_setup*`, `*smoke*` | Execution/validity checks, not pooled with scientific results |

Use the [campaign index](../docs/README.md) for conclusions and protocols. Keep
frozen source snapshots, checkpoint hashes, and data splits beside their runs.
A fresh clone needs regenerated or separately supplied artifacts for replay.
