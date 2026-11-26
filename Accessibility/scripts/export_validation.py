"""Package one completed validation campaign, with checksums and dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,sha


def main(run,output):
    audit=json.loads((run/'report/audit.json').read_text())
    assert audit['runs']==dict(A=80,B=240,C=160)
    repo=ROOT.parent
    roots=[run]+[ROOT/p for p in ['src','scripts','tests','configs']]+[repo/'CompositionalMVP/vendor/dsreg']
    files={p for root in roots for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts
           and 'superseded_energy_score' not in p.parts and p.suffix!='.pyc'}
    files.update((ROOT/'slurm').glob('*.slurm'))
    files.update(ROOT/p for p in ['docs/protocols/VALIDATION_PROTOCOL.md','docs/reports/VALIDATION_RESULTS.md','docs/reports/ANCHOR_REMOVAL_IDENTIFIABILITY.md',
                                 'requirements.txt','resources/validation_handoff.md'])
    files.update(repo/p for p in ['CompositionalMVP/image_dsreg_adapter.py','SIGReg/objective.py','SIGReg/sigreg_full_matrix.py'])
    records={str(p.relative_to(repo)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(files)}
    readme=f'''# Twenty-seed validation audit

Complete scope: A/D reliability and label efficiency; B unknown/removed anchors;
C four structural regimes at two fit budgets. This contains every per-seed result,
checkpoint, recovery state, source snapshot, configuration and captured Slurm log,
plus the DSReg adapter/vendor and SIGReg dependencies. Old pilot campaigns and
reference PDFs are not part of this archive. The superseded energy-only anchor
runs remain on disk separately; this bundle contains all final runs, with the
protocol amendment and scheduler records documenting that correction. All
numerical data are synthetic.

Verify AUDIT_MANIFEST.json SHA-256 and byte sizes before regenerating reports.
With Python and Accessibility/requirements.txt, from the extracted directory:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/validation-audit-mpl
python -m unittest discover -s Accessibility/tests -v
python Accessibility/scripts/report_validation.py --input {run.relative_to(repo)}
```

Report regeneration needs no GPU. Retraining requires Slurm/GPU or an equivalent
CUDA allocation; consult Accessibility/docs/protocols/VALIDATION_PROTOCOL.md and validation_train.slurm.
The source snapshots preserve what each task actually ran. Top-level source
contains final reporting fixes. Checkpoints are trusted project PyTorch payloads.
No upload to an external service was performed.
'''
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        archive.writestr('AUDIT_README.md',readme)
        archive.writestr('AUDIT_MANIFEST.json',json.dumps(records,indent=2)+'\n')
        for name,record in records.items():
            content=(repo/name).read_bytes()
            assert hashlib.sha256(content).hexdigest()==record['sha256']
            archive.writestr(name,content)
    print(json.dumps(dict(path=str(output),bytes=output.stat().st_size,files=len(records),sha256=sha(output))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.input.resolve(),a.output.resolve())
