"""Snapshot and submit the bounded pilot. Return immediately after Slurm accepts it."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,save,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/reusable_pilot_v1');a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    snapshot=out/'source';snapshot.mkdir();(out/'logs').mkdir()
    shutil.copytree(ROOT/'results/reusable_setup_checks',out/'setup_checks')
    for name in ['src','scripts','configs','tests','vendor/reuse_reference','vendor/order_reference','slurm']:
        shutil.copytree(ROOT/name,snapshot/'Accessibility'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','logs'))
    for name in ['resources/reusable_interactions_handoff.md','resources/reuse_reference_README.md','resources/reuse_reference_expected.json',
                 'docs/protocols/REUSABLE_INTERACTIONS_PROTOCOL.md','requirements.txt']:
        dest=snapshot/'Accessibility'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for name in ['objective.py','sigreg_full_matrix.py']:
        dest=snapshot/'SIGReg'/name;dest.parent.mkdir(exist_ok=True);shutil.copy2(ROOT.parent/'SIGReg'/name,dest)
    files={str(f.relative_to(snapshot)):sha(f) for f in snapshot.rglob('*') if f.is_file()}
    save(out/'source_manifest.json',files)
    cfg=json.loads((ROOT/'configs/reusable_interactions.json').read_text())
    for i in range(cfg['seed_count']):
        base=Path(cfg['base_root'])/f'seed_{i:02d}';m=json.loads((base/'base_complete.json').read_text())
        assert sha(base/'encoder.pt')==m['checkpoint_sha256']
        assert sha(base/'recovery.npz')==m['recovery_sha256']
    env=dict(os.environ,REPO_ROOT=str(snapshot),OUTPUT=str(out))
    jobs={};record=dict(output=str(out),source=str(snapshot),config=cfg,jobs=jobs,source_manifest_sha256=sha(out/'source_manifest.json'))
    def submit(name,script,dependency=None,stage=None):
        args=['sbatch','--parsable','--kill-on-invalid-dep=yes','--output='+str(out/'logs'/(name+'_%A_%a.log'))]
        if dependency:args+=['--dependency='+dependency]
        child=dict(env)
        if stage:child['STAGE']=stage
        result=subprocess.run(args+[str(snapshot/'Accessibility/slurm'/script)],env=child,check=True,capture_output=True,text=True)
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError('Unexpected submission response: '+result.stdout)
        jobs[name]=job;save(out/'submission.json',record);print(name,job,flush=True)
        return job
    # Persist each accepted ID immediately, so a partial submission is auditable.
    reference=submit('reference','reusable_reference.slurm')
    diagnostic=submit('diagnostics','reusable_diagnostics.slurm')
    oracle=submit('oracle','reusable_pilot.slurm','afterok:'+reference,'oracle')
    learned=submit('learned','reusable_pilot.slurm','afterok:'+oracle,'learned')
    report=submit('report','reusable_report.slurm','afterany:'+':'.join([reference,diagnostic,oracle,learned]))
    status=ROOT/'docs/reports/REUSABLE_INTERACTIONS_RESULTS.md'
    text=status.read_text().replace('Status: implementation checked; Slurm submission pending. No new experimental\nresults are claimed here.',
        'Status: submitted to Slurm; results have not been inspected. No new experimental\nresults are claimed here.\n\n'+
        '\n'.join('- '+name+': `'+job+'`' for name,job in jobs.items()))
    status.write_text(text)
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
