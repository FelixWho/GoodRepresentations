"""Export the frozen-head campaign, including its required pretrained artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    repo, run = ROOT.parent, a.input.resolve()
    audit = json.loads((run/'report/audit.json').read_text())
    assert audit['complete_seeds'] == 20
    first = json.loads((run/'s100/complete.json').read_text())
    cfg = first['config']
    files = {f for f in run.rglob('*') if f.is_file()}
    for folder in [ROOT/'results/interaction_controls', ROOT/'results/interactions_smoke']:
        files.update(f for f in folder.rglob('*') if f.is_file())
    files = {f for f in files if '__pycache__' not in f.parts and f.suffix != '.pyc'}
    # Restore the exact historical sources at their original archive paths.
    # Protocols may have moved, and current code may have changed since the run.
    sources = {relative: run/'s100/source_snapshot'/relative for relative in first['source_hashes']}
    for relative, source in sources.items():
        assert sha(source) == first['source_hashes'][relative], relative
    files.update(ROOT/f for f in ['scripts/report_interactions.py', 'scripts/export_interactions.py',
                                  'docs/reports/INTERACTION_RESULTS.md', 'docs/protocols/INTERACTION_PROTOCOL.md',
                                  'resources/interaction_handoff.md',
                                  'slurm/interaction_controls.slurm', 'requirements.txt'])
    for s in cfg['seeds']:
        source = repo/cfg['source_campaign']/'A'/f's{s}'/'jepa'
        files.update(source/f for f in ['encoder.pt', 'unlabeled_axes.npz', 'complete.json',
                                       'unlabeled_fit.json', 'fit.json'])
    manifest = {str(f.relative_to(repo)): dict(sha256=sha(f), bytes=f.stat().st_size) for f in sorted(files)}
    manifest.update({name: dict(sha256=sha(p), bytes=p.stat().st_size) for name, p in sources.items()})
    readme = f'''# Frozen JEPA interaction-head audit

This bundle contains all 20 final seeds, the three-seed smoke test, unchanged
supplied control scripts/results, head fitting states, source snapshots, Slurm
logs, and the 20 pretrained JEPA checkpoints and label-free recovery states
needed to rerun the new experiment. The old validation campaign is included only
to supply these fixed inputs; this is not a complete archive of that campaign.
Verify every SHA-256/size in AUDIT_MANIFEST.json and the ZIP CRC before use.

Observed runtime: Python 3.9.21, NumPy 2.0.2, SciPy 1.13.1, PyTorch 2.8.0+cu128,
Matplotlib 3.9.4. These satisfy Accessibility/requirements.txt. CPU inference
suffices. The supplied controls' newer exact package pins were not installed;
all six unmodified checks passed in the listed research environment.

From this extracted directory:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/interaction-audit-mpl
python -m unittest discover -s Accessibility/tests -p test_interactions.py -v
python Accessibility/scripts/report_interactions.py --input {run.relative_to(repo)}
python Accessibility/results/interaction_controls/bundle/run_checks.py
# Re-evaluate one fixed seed on CPU into a new directory:
python Accessibility/scripts/evaluate_interactions.py --index 0 \\
  --output Accessibility/results/interaction_reproduction
```

For the complete array, set REPO_ROOT to this extracted directory and PYTHON to
your environment before submitting Accessibility/slurm/interactions.slurm.
The configuration references bundled fixed inputs by repository-relative path.
Neither encoder training nor recovery is repeated or tuned. Checkpoints are
trusted project PyTorch payloads. No data were uploaded to an external service.
'''
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.output, 'x', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr('AUDIT_README.md', readme)
        z.writestr('AUDIT_MANIFEST.json', json.dumps(manifest, indent=2)+'\n')
        for name, record in manifest.items():
            content = sources.get(name, repo/name).read_bytes()
            assert hashlib.sha256(content).hexdigest() == record['sha256']
            z.writestr(name, content)
    print(json.dumps(dict(path=str(a.output), bytes=a.output.stat().st_size,
                          files=len(manifest), sha256=sha(a.output))))


if __name__ == '__main__':
    main()
