"""Snapshot, submit three-seed smoke workers and return; never expand automatically."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,save,sha
from src.campaign import HistoricalWorld
from report_campaign import TITLES


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/next_campaign_v1');a=p.parse_args()
    cfg=json.loads((ROOT/'configs/next_campaign.json').read_text())
    for seed in cfg['seeds']:HistoricalWorld(cfg,seed)
    checks=ROOT/'results/campaign_setup_v1'
    for stage in ['oracle','joint','distortion','reuse','objectives']:
        result=json.loads((checks/stage/'seed_00/complete.json').read_text())
        if not result['complete']:raise ValueError('Incomplete local pipeline check: '+stage)
    validation=json.loads((checks/'validation.json').read_text())
    if not validation['tests_passed'] or not validation.get('nonlinear_view_prediction_checked'):raise ValueError('Checks must pass before submission')
    for name,digest in validation['source_hashes'].items():
        if sha(ROOT.parent/name)!=digest:raise ValueError('Implementation changed after validation: '+name)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'logs').mkdir()
    snapshot=out/'source';snapshot.mkdir()
    for name in ['src','scripts','configs','tests','vendor','slurm']:
        shutil.copytree(ROOT/name,snapshot/'Accessibility'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','logs'))
    for name in ['docs/protocols/NEXT_CAMPAIGN_PROTOCOL.md','resources/next_campaign_handoff.md','requirements.txt']:
        dest=snapshot/'Accessibility'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    for name in ['image_dsreg_adapter.py','vendor/dsreg']:
        source=ROOT.parent/'CompositionalMVP'/name;dest=snapshot/'CompositionalMVP'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if source.is_dir():shutil.copytree(source,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        else:shutil.copy2(source,dest)
    for name in ['objective.py','sigreg_full_matrix.py']:
        dest=snapshot/'SIGReg'/name;dest.parent.mkdir(exist_ok=True);shutil.copy2(ROOT.parent/'SIGReg'/name,dest)
    shutil.copytree(checks,out/'setup_checks')
    save(out/'source_manifest.json',{str(f.relative_to(snapshot)):sha(f) for f in snapshot.rglob('*') if f.is_file()})
    jobs={};record=dict(config=cfg,jobs=jobs,output=str(out),source=str(snapshot),source_manifest_sha256=sha(out/'source_manifest.json'),
        scope='three-seed smoke only; no automatic confirmation',status='submitting')
    save(out/'submission.json',record)
    env=dict(os.environ,REPO_ROOT=str(snapshot),OUTPUT=str(out))
    def submit(name,dependency=None,report=False):
        command=['sbatch','--parsable','--kill-on-invalid-dep=yes','--job-name=reuse-'+name,
                 '--time='+str(cfg['slurm_minutes'][name]),
                 '--output='+str(out/'logs'/(name+'_%A_%a.log'))]
        if dependency:command+=['--dependency='+dependency]
        script='campaign_report.slurm' if report else 'campaign.slurm'
        result=subprocess.run(command+[str(snapshot/'Accessibility/slurm'/script)],env=dict(env,STAGE=name),check=True,capture_output=True,text=True)
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError('Unexpected submission response: '+result.stdout)
        jobs[name]=job;save(out/'submission.json',record);print(name,job,flush=True);return job
    oracle=submit('oracle')
    submit('joint');submit('distortion')
    submit('reuse','afterok:'+oracle)
    submit('objectives')
    submit('report','afterany:'+':'.join(jobs.values()),report=True)
    record['status']='submitted';save(out/'submission.json',record)
    for filename,title in TITLES.items():
        (ROOT/'docs/reports'/(filename+'.md')).write_text(f'# {title}\n\nStatus: three-seed smoke submitted; results have not been inspected.\n\n'
            f'[Generated report](../../results/next_campaign_v1/{filename}.md) will be written after the workers finish. '
            '[Frozen protocol](../protocols/NEXT_CAMPAIGN_PROTOCOL.md), [submission record](../../results/next_campaign_v1/submission.json), '
            '[raw outputs](../../results/next_campaign_v1/).\n\n'
            +'\n'.join('- '+name+': `'+job+'`' for name,job in jobs.items())
            +'\n\nNo approximately20-seed expansion has been submitted. Review the smoke results first.\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
