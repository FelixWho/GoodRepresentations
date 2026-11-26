"""Submit only the three-seed weight sweep, with source snapshots and short limits."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,read_json,save,sha
from src.weight_sweep import settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/weight_sweep_v1')
    a = p.parse_args()
    sweep, _ = settings()
    checks = ROOT/'results/weight_sweep_setup_v1'
    validation = read_json(checks/'validation.json')
    if not all(validation[k] for k in ['tests_passed','pipeline_passed','report_passed']):
        raise ValueError('Local checks are incomplete')
    for name,digest in validation['source_hashes'].items():
        if sha(ROOT.parent/name)!=digest:
            raise ValueError('Source changed after validation: '+name)
    out = a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'logs').mkdir()
    snapshot = out/'source'
    snapshot.mkdir()
    sources = [ROOT/name for name in [
        'src','scripts','configs','tests','vendor','slurm',
        'docs/protocols/DISENTANGLEMENT_WEIGHT_SWEEP_PROTOCOL.md','resources/weight_sweep_handoff.md','requirements.txt']]
    sources += [ROOT.parent/name for name in [
        'CompositionalMVP/image_dsreg_adapter.py','CompositionalMVP/vendor/dsreg',
        'SIGReg/objective.py','SIGReg/sigreg_full_matrix.py']]
    for source in sources:
        dest = snapshot/source.relative_to(ROOT.parent)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if source.is_dir():
            shutil.copytree(source,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc','logs'))
        else:
            shutil.copy2(source,dest)
    shutil.copytree(checks,out/'setup_checks')
    save(out/'config.json',sweep)
    save(out/'source_manifest.json',{str(f.relative_to(snapshot)):sha(f) for f in snapshot.rglob('*') if f.is_file()})
    env=dict(os.environ,REPO_ROOT=str(snapshot),OUTPUT=str(out))
    jobs={}
    record=dict(config=sweep,jobs=jobs,output=str(out),source=str(snapshot),source_manifest_sha256=sha(out/'source_manifest.json'),status='submitting')
    save(out/'submission.json',record)
    def submit(stage,dependency=None,gpu=False):
        command=['sbatch','--parsable','--kill-on-invalid-dep=yes','--job-name=weight-'+stage,
            '--time='+str(sweep['slurm_minutes'][stage]),'--output='+str(out/'logs'/(stage+'_%A_%a.log'))]
        if dependency:command+=['--dependency='+dependency]
        if gpu:command+=['--array=0-'+str(len(sweep['worlds'])*len(sweep['seeds'])-1)+'%'+str(sweep['array_concurrency'])]
        script='weight_sweep.slurm' if gpu else 'weight_sweep_cpu.slurm'
        result=subprocess.run(command+[str(snapshot/'Accessibility/slurm'/script)],env=dict(env,STAGE=stage),check=True,capture_output=True,text=True)
        job=result.stdout.strip().split(';')[0]
        if not job.isdigit():raise RuntimeError(result.stdout)
        jobs[stage]=job
        save(out/'submission.json',record)
        print(stage,job,flush=True)
        return job
    prepare=submit('prepare',gpu=True)
    plan=submit('plan','afterok:'+prepare)
    train=submit('train','afterok:'+plan,gpu=True)
    select=submit('select','afterany:'+train)
    evaluate=submit('evaluate','afterok:'+select,gpu=True)
    submit('report','afterany:'+evaluate)
    record['status']='submitted'
    save(out/'submission.json',record)
    (ROOT/'docs/reports/DISENTANGLEMENT_WEIGHT_SWEEP_RESULTS.md').write_text('# Disentanglement regularization strength sweep\n\nStatus: three-seed sweep submitted; results have not been inspected.\n\n'
        '[Protocol](../protocols/DISENTANGLEMENT_WEIGHT_SWEEP_PROTOCOL.md) · [Detailed report](../../results/weight_sweep_v1/DISENTANGLEMENT_WEIGHT_SWEEP_RESULTS.md) '
        '(generated after workers finish) · [Submission record](../../results/weight_sweep_v1/submission.json).\n\n'
        +'\n'.join('- '+name+': `'+job+'`' for name,job in jobs.items())
        +'\n\nRaw weights 0, 0.01, 0.1, 1, 10, 100; any additional gradient-calibrated weights will be recorded before training. '
        'Historical/original worlds and sparse/dense controls use three matched seeds. Confirmatory runs are conditional on valid smoke improvements.\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
