"""Build a local audit ZIP with raw results and both repository dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, sha


def main(run, followup, output, compact=False):
    repo = ROOT.parent
    roots = [ROOT/p for p in ['src','scripts','tests','configs','resources','reproduction','slurm']]
    roots += [run, followup, repo/'CompositionalMVP/vendor/dsreg']
    files = {p for root in roots for p in root.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    files.update(ROOT.glob('*.md'))
    files.update((ROOT/'docs').rglob('*.md'))
    files.update([ROOT/'requirements.txt', repo/'CompositionalMVP/image_dsreg_adapter.py',
                  repo/'SIGReg/objective.py', repo/'SIGReg/sigreg_full_matrix.py'])
    if compact:
        # Retain every input needed by report_followup and its frozen replays.
        worlds = json.loads((followup/'manifest.json').read_text())['plan']['worlds']
        selected = {p.name for p in (run/'learned_jepa').iterdir()
                    if p.is_dir() and any(p.name.startswith(w+'__') for w in worlds)}
        def keep(p):
            if p.is_relative_to(ROOT/'resources') or p.is_relative_to(ROOT/'reproduction'):
                return False
            if p.is_relative_to(run):
                parts = p.relative_to(run).parts
                return (len(parts) == 1 or parts[0] == 'source_snapshot' or
                        (parts[0] in ['learned_jepa','axis_recovery','probes'] and len(parts)>1 and parts[1] in selected))
            if p.is_relative_to(followup/'report'):
                return p.name in ['audit.json','tables.json','paired_pca.png']
            return True
        files = {p for p in files if keep(p)}
    records = {str(p.relative_to(repo)):dict(sha256=sha(p), bytes=p.stat().st_size)
               for p in sorted(files)}
    intro = f'''# Accessibility independent audit bundle

This archive includes raw GPU results and checkpoints, the paired follow-up,
original source snapshots, reproduction outputs, configs and Slurm logs.
DSReg's observation-only adapter and pinned upstream package are included under
CompositionalMVP; SIGReg's two required source modules are under SIGReg.
No data export to an external service was performed.

From this extracted directory, with Python and Accessibility/requirements.txt:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/accessibility-audit-mpl
python -m unittest discover -s Accessibility/tests -v
python Accessibility/scripts/report.py --input {run.relative_to(repo)}
python Accessibility/scripts/report_followup.py --input {followup.relative_to(repo)} --source {run.relative_to(repo)}
```

These commands verify the saved results without training encoders. To recompute
the follow-up, use Accessibility/scripts/followup.py with the same --source and
a new --output directory, preferably through its Slurm launcher. Reports link
to further methodology and limitations. Source snapshots preserve historical
code; top-level source includes the follow-up changes.

AUDIT_MANIFEST.json lists every payload file's SHA-256 and size. Verify it before
regenerating reports (which update their audit metadata and figures). The
archive contains trusted project checkpoints; loading them uses PyTorch pickle.
The numerical data are synthetic and regenerated deterministically by split
name and seed, not downloaded datasets. DSReg is pinned to upstream commit
b7cecd114f74d5f173fdf3e37ef411be65a887d0; provenance is in each fit record.
'''
    if compact:
        intro = intro.replace('original source snapshots, reproduction outputs, configs and Slurm logs.',
                              'source snapshots, configs and Slurm logs.')
        intro = intro.replace(f'python Accessibility/scripts/report.py --input {run.relative_to(repo)}\n', '')
        intro += '''
Compact scope: all 27 follow-up runs and all 36 original nonlinear-world
encoder/axis/probe runs used by its paired comparisons are included, byte exact.
Unrelated Gaussian-world experiments, reference PDFs/reproduction archives and
redundant expanded tables are omitted. report_followup.py regenerates the full
follow-up tables; the older all-108-run report.py requires the larger archive.
This is a complete archive for the stated audit scope, not a split ZIP fragment.
'''
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('AUDIT_README.md', intro)
        archive.writestr('AUDIT_MANIFEST.json', json.dumps(records, indent=2)+'\n')
        for filename, record in records.items():
            content = (repo/filename).read_bytes()
            assert hashlib.sha256(content).hexdigest() == record['sha256'], f'File changed: {filename}'
            archive.writestr(filename, content)
    print(json.dumps(dict(path=str(output), files=len(records), bytes=output.stat().st_size, sha256=sha(output))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'results/slurm_4647432')
    p.add_argument('--followup', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compact', action='store_true', help='Complete follow-up audit without unrelated experiments and references')
    a = p.parse_args()
    main(a.run.resolve(), a.followup.resolve(), a.output.resolve(), a.compact)
