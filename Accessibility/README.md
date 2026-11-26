# Interaction accessibility experiments

This strand asks when a learned representation preserves information in a form
that makes interactions inexpensive to read out. Factor recovery, nonlinear
accessibility, and reusable computation are separate claims. The broader goal
is defined in the [repository overview](../README.md).

## Current evidence

The five-track campaign has finished, including its smoke checks and reports:

| Track | Main runs | Question |
|---|---:|---|
| D1 | 24/24 | Can flexible decoders recover the needed information from frozen JEPA codes? |
| D2 | 24/24 | Can projections and full quadratic features help without supplied factor axes? |
| D3 | 24/24 | How do local coverage, conditioning, and function sharing affect recovery? |
| D4 | 3/3 | Does the approach help on held-out Shapes3D combinations? |
| D5 | 24/24 | Do learned kernel functions improve compact interaction features? |

Read the [synthesis](docs/reports/COMPOSITIONALITY_RESEARCH_SYNTHESIS.md) and
[frozen design](docs/protocols/PARALLEL_TRACKS_PROTOCOL.md). The
[document index](docs/README.md) links the earlier campaigns, protocols, and
conclusions. Detailed tables and checkpoints are local under
`results/parallel_tracks_v1/`; links into `results/` require those artifacts.

## Working layout

| Directory | Contents |
|---|---|
| `src/` | Shared worlds, objectives, recovery methods, heads, and evaluation helpers |
| `scripts/` | Training, evaluation, submission, reporting, and export entry points |
| `configs/` | Fixed experiment budgets and seed lists |
| `slurm/` | GPU workers and CPU validation/report jobs |
| `tests/` | Scientific validity and implementation checks |
| `docs/protocols/` | Frozen experimental designs |
| `docs/reports/` | Concise conclusions and links to full local reports |
| `resources/`, `vendor/`, `reproduction/archive/` | Supplied handoffs and pinned reference implementations |
| `results/`, `exports/` | Ignored local artifacts; never add raw outputs to Git |

Older source modules remain because current experiments reuse them. The
[historical guide](docs/HISTORY.md) records original launch commands and design
details; its submission-time descriptions are historical, not current job status.

## Run and verify

From the repository root, use Python with `Accessibility/requirements.txt`:

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s Accessibility/tests
python3 Accessibility/scripts/submit_parallel_track.py --help
python3 Accessibility/scripts/report_parallel_tracks.py --help
```

New runs use `submit_parallel_track.py --track D1 --output /absolute/fresh/path`
(and D2–D5). It submits smoke checks and their gated main runs to Slurm, then
returns. Read the protocol before launching; do not overwrite an existing run
or pool a new run with old results. Some tracks reuse frozen encoders from
`results/reuse_confirmation_v1/`, and D4 needs the prepared Shapes3D cache.

The Slurm scripts accept `PYTHON` and `REPO_ROOT`; inspect their defaults for
your cluster. Request wall time based on measured runtimes with a modest buffer.
Current source changes require renewed validation before a launcher with a
source-hash gate can submit. Existing snapshots preserve the original runs.

All methods share prescribed splits, examples, and label noise where applicable.
Latent labels enter only explicitly identified diagnostics or downstream readouts.
Read reports for supplied structure, finite-reader limits, failed controls, and
paired uncertainty across independent worlds.
