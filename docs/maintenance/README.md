# Repository cleanup — November 26, 2026

The repository now separates source, readable research documents, curated
historical evidence, and local generated outputs.

## Changes

- Replaced the long root README with a research and navigation guide. Preserved
  its detailed SIGReg discussion in `SIGReg/docs/OVERVIEW.md`.
- Moved Accessibility protocols and reports into `docs/protocols/` and
  `docs/reports/`; retained the earlier narrative in `docs/HISTORY.md`.
- Moved 48 CompositionalMVP documents into reports, history, and reviews. Its
  entry README now links a document index and the full historical overview.
- Consolidated SIGReg narrative documents under its existing `docs/` directory
  and moved the loose class-note PDFs from `output/pdf/` to `SIGReg/theory/notes/`.
- Removed 2,316 generated artifact paths from Git's index. Their local contents
  remain in place, including historical source snapshots and raw numerical data.
  This does not rewrite Git history or reclaim old Git objects.
- Retained 123 selected reports, figures, and audit records (about 10.5 MiB) under
  the strands' `docs/evidence/` directories. These are historical snapshots;
  raw per-run outputs are not versioned. Test fixtures remain versioned.
- Deleted 1,417 disposable files, totaling 196.9 MiB:
  Python caches and byte-identical extracted copies of existing audit ZIP entries.
  Kept the ZIPs and unique verification outputs. Those outputs are now under
  `Accessibility/exports/verification/`, still ignored by Git.
- Simplified `.gitignore`, retaining local environments, secrets, caches, logs,
  generated experiments, exports, and LaTeX build exclusions.

The earlier artifact removal inventory is preserved as
[artifact_cleanup_2026-11-21.json](artifact_cleanup_2026-11-21.json). Some large
historical checkpoints were removed then; this cleanup did not restore them.

## Compatibility and validation

All recent Slurm jobs had completed before cleanup. Their frozen source
snapshots and research outputs were preserved. Shared source modules retain their import paths. The DSReg dependency, reference
archives, and three hash-locked CompositionalMVP proposals retain their paths
and contents. No cancelled work was resumed.

Launchers and exporters follow the new document paths. Report generators resolve
both old and new layouts inside frozen snapshots. The interaction exporter
restores historical source bytes at their original archive paths and checks
those hashes before packaging. Existing validation certificates remain unchanged;
launchers correctly require renewed validation after current source changes.

Validation: 72 Accessibility tests, 26 SIGReg tests, and 98 CompositionalMVP tests
passed. The interaction audit ZIP rebuilt successfully. Protocol path checks,
new-document links, ignore rules, and frozen-source/proposal hashes were checked.
The full Markdown math checker still flags pre-existing delimiter conventions in
supplied handoffs and historical proposals; those inputs were not reformatted.

A fresh checkout contains code, configs, documents, and fixtures. Replaying saved
runs or regenerating their reports requires separately retained or regenerated
local artifacts. New experiments should write only under ignored `results/`.
