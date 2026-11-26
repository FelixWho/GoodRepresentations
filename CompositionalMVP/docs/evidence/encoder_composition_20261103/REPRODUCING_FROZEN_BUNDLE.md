# Frozen source bundle

The campaign sources and their adjacent approved proposal, audit and implementation notes are copied without changing their bytes. Runtime environment metadata is included when available.

For a fresh reproduction, use the frozen generator and reference grader to prepare a new output directory, then run the frozen experiment driver against that new directory with the original four-worker setting.

To resume this existing campaign using the frozen driver, first copy the entire `sources` bundle to a separate directory, then invoke that copy with this campaign as `--root`. Directly invoking `sources/composition_experiment.py` against its own enclosing campaign causes the original driver to copy source files onto themselves; it does not guard that archive-only case. Do not start a second driver while a campaign is running.

Read-only replay needs no source copying: run `audit_sources/audit_composition_postrun.py` with the campaign directory argument, then `audit_composition_diagnostics.py`, then `audit_composition_finalize.py`. No training is performed by these audit scripts.
