# CompositionalMVP

**What makes a learned representation good?** This folder records exploratory
work on factor recovery, interaction accessibility, and reusable computation.
Compositionality is one candidate property; it is not assumed to be necessary
for every useful representation. The goal is a precise hypothesis, a theorem
or counterexample, and a practical consequence. See [AGENTS.md](../AGENTS.md).

Information preservation, disentanglement, easy readout, and generalization to
new combinations require separate evidence. Historical tasks sometimes supply
extra structure or supervision; their reports state those limits. Weak gradients
or failed optimization do not establish a claim about population optima.

## Navigate the work

- [Document index](docs/README.md): reports, proposal reviews, and historical designs.
- [Full historical overview](docs/history/OVERVIEW.md): completed, failed,
  unimplemented, and cancelled experiments, with their original interpretation.
- [Initial experiment report](docs/reports/REPORT.md) and
  [image DSReg report](IMAGE_DSREG_MVP_REPORT.md).
- [Current interaction experiments](../Accessibility/README.md).
- [Retained evidence](docs/evidence/) and [local artifact guide](results/README.md).

The Matryoshka campaign remains cancelled. Proposal reviews are historical
records, not approval to resume work or evidence of empirical success.

## Code and artifact layout

The Python modules retain their established paths because runners, audits, and
Accessibility import them directly. Tests are `test_*.py`; the small numerical
fixture and its provenance live in `fixtures/`. Pinned dependencies are in
`vendor/`. Install `requirements-matryoshka.txt` for this strand's tests.

Reports, reviews, and design history are under `docs/`. Three proposals have
hardcoded content hashes, and a few runtime-required documents remain beside
the code. Preserve their bytes when doing organizational edits.

Raw runs, checkpoints, logs, and JSON/CSV outputs stay in the ignored `results/`
directory. Selected historical evidence is versioned under `docs/evidence/`;
a fresh clone needs regenerated or separately supplied raw artifacts to replay
saved-run audits. The source and numerical test fixtures remain versioned.
