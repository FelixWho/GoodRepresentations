# Reusable interaction functions

Status: submitted to Slurm; results have not been inspected. No new experimental
results are claimed here.

- reference: `4662324`
- diagnostics: `4662325`
- oracle: `4662326`
- learned: `4662327`
- report: `4662328`

The [protocol](../protocols/REUSABLE_INTERACTIONS_PROTOCOL.md) specifies the unchanged
12-seed supplied reproduction, three-seed oracle and saved-JEPA pilots, and
saved-checkpoint scale/selection/allocation diagnostics. Twenty-seed expansion
and new encoder training are not included.

The batch reporter will write results to
[the generated report](../../results/reusable_pilot_v1/REUSABLE_INTERACTIONS_RESULTS.md),
with full tables in `results/reusable_pilot_v1/summary.json`. Submission IDs and
frozen source hashes are recorded in `results/reusable_pilot_v1/submission.json`.
