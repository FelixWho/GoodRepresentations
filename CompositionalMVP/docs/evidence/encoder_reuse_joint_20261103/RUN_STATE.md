# Encoder reuse campaign execution

The campaign is complete. It used the approved proposal and independently
accepted code snapshots in this directory. All 45 source fits, 54 encodings,
162 common readouts, 18 actual-library evaluations, and nine separate oracle
diagnostics completed without runtime failure. The independent output replay
passed; the full prespecified scientific success criteria did not pass.

See [the result report](REPORT.md), [figure](summary.png), and
[independent replay audit](postrun_audit.md). Learner sources and main outputs
remain identical to the accepted/frozen hashes. The commands below record
the executed phases; do not prepare over this existing result directory.

Run from `/Users/felixhu/src/GoodRepresentations`:

```sh
.venv/bin/python CompositionalMVP/encoder_reuse_experiment.py --phase run \
  --output CompositionalMVP/results/encoder_reuse_joint_20261103 --workers 3
```

This command completes warm-up, all 45 source fits, all 54 encodings, all 162
common probes, the 18 actual-library evaluations (including treatment scratch
controls), and the main freeze record. Fixed configurations and source hashes
are in `manifest.json`; completion markers and durable failures are checked.

After `main_frozen.json` was written, the separate diagnostic/grading phases ran:

```sh
.venv/bin/python CompositionalMVP/encoder_reuse_grade.py --phase oracle \
  --output CompositionalMVP/results/encoder_reuse_joint_20261103 --workers 3
.venv/bin/python CompositionalMVP/encoder_reuse_grade.py --phase grade \
  --output CompositionalMVP/results/encoder_reuse_joint_20261103
.venv/bin/python CompositionalMVP/report_encoder_reuse_results.py \
  --output CompositionalMVP/results/encoder_reuse_joint_20261103
```

The independent implementation auditor's post-freeze replay checked 6,804
target records and 94,644 prediction arrays. The figure was visually inspected
and the report linked from the project README. No additional training or loss
tuning was performed after looking at results.

The independent agent is `/root/encoder_implementation_auditor`. It has already
accepted the code, verified reuse-only updates through the real optimizer,
audited public data, and checked task gradients in the first completed real
reuse run. Its completed postrun audit did not alter learner files.

Private grading and oracle arrays must not be opened before the main freeze.
The primary hypothesis can fail; passing source prediction or factor recovery
alone is insufficient. Keep every dataset and seed in the report.
