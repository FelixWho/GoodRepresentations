# Saved experiment sets

- **[slurm_4647432](slurm_4647432/)**: primary completed H100 experiment; 108
  encoders, frozen recovery and downstream probes, constructed controls and
  [tables/figures](slurm_4647432/report/). See [conclusions](../REPORT.md).
- `learned_jepa/`: earlier CPU pilot, completed before the Slurm instruction.
  It has its own manifest and source snapshot. It is not pooled with GPU results.
- `controls/`: early CPU constructed-recovery checks. The primary Slurm run
  reran these with the same fixed design; the report uses the Slurm outputs.
- `smoke/` and job-local `smoke*`: short execution checks, excluded from results.

The supplied archive and its independent rerun live in
[reproduction/](../reproduction/), separate from all new experiments. All generated
results, including JSON/CSV tables and figures, remain local and are ignored by
Git. This guide is the only tracked file in this directory. The rerun working
copy is also ignored; the supplied reference archive remains versioned. Every
reported learned result is tied to verified checkpoint and rotation hashes.
