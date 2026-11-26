# GoodRepresentations

**What makes a learned representation good?** We study self-supervised
representation learning, especially JEPA/LeJEPA, looking for a precise,
theoretically meaningful property with a practical consequence.

The target contribution is a testable hypothesis, a theorem or counterexample,
and a useful regularizer or evaluation criterion. Disentanglement,
compositionality, and interaction accessibility are candidate properties, not
assumed requirements for every good representation. Prefer one concrete
mathematical question and a minimal experiment over another broad sweep.

[AGENTS.md](AGENTS.md) records the research priorities, assumptions, and working
principles. Historical handoffs and proposed campaigns do not authorize new runs.

## Start here

| Strand | Question | Read |
|---|---|---|
| [Accessibility](Accessibility/README.md) | When do factor recovery and shared interaction functions make information easier to read out? | [Latest five-track synthesis](Accessibility/docs/reports/COMPOSITIONALITY_RESEARCH_SYNTHESIS.md), [campaign index](Accessibility/docs/README.md) |
| [SIGReg](SIGReg/README.md) | What information can Gaussian regularization suppress, and can an objective prevent this? | [Research overview](SIGReg/docs/OVERVIEW.md), [precision sampling](SIGReg/docs/PRECISION_SAMPLING.md), [nonlinear theorem](SIGReg/theory/NONLINEAR_SIGREG_COLLAPSE.md) |
| [CompositionalMVP](CompositionalMVP/README.md) | What did the earlier composition and reuse experiments establish? | [Historical documents](CompositionalMVP/docs/README.md) |
| [Papers](papers/README.md) | Which prior methods and assumptions are relevant? | Local papers and reading guide |

The latest Accessibility campaign is complete: 24 main seeds each for D1, D2,
D3, and D5; three Shapes3D seeds for D4. Its conclusions remain conditional on
the stated coordinate, observation, and readout assumptions.

## Layout and artifact policy

- Each strand owns its source, tests, and `docs/`.
- `Accessibility/configs/`, `scripts/`, and `slurm/` contain experiment definitions
  and entry points; `resources/` and `reproduction/archive/` preserve supplied inputs.
- `docs/evidence/` within SIGReg and CompositionalMVP contains selected historical
  reports, figures, and audit records. These are snapshots, not fresh executions.
- Every `results/` directory is local and gitignored, except its README.
  Checkpoints, datasets, raw JSON/CSV, logs, and exports stay out of Git.
- Frozen source snapshots and raw results remain beside their original runs.
  A fresh clone needs regenerated or separately supplied artifacts to replay
  those runs or rebuild their reports. Unit tests retain their small fixtures.

The [cleanup record](docs/maintenance/README.md) explains the reorganization and
what was retained. Source files reused by older and newer experiments keep their
existing paths; three hash-locked CompositionalMVP proposals also retain theirs.

## Local checks

Use an environment with the relevant strand's `requirements.txt` installed:

```bash
python3 -m unittest discover -s SIGReg -p 'test_*.py'
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s Accessibility/tests
python3 scripts/check_markdown_math.py
```

[Accessibility's guide](Accessibility/README.md) covers Slurm entry points.
[SIGReg's reproduction guide](SIGReg/docs/REPRODUCING.md) covers local experiments;
`make help` lists its shortcuts. Reports distinguish execution checks, pilots,
confirmation runs, failed conditions, and cancelled work.
