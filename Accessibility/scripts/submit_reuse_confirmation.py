"""Submit three-world checks and their prespecified, implementation-gated confirmation."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, read_json, save, sha
from report_reuse_confirmation import TITLES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/reuse_confirmation_v1')
    a = p.parse_args()
    cfg = read_json(ROOT/'configs/reuse_confirmation.json')
    checks = ROOT/'results/reuse_confirmation_setup_v2'
    validation = read_json(checks/'validation.json')
    if not all(validation[k] for k in ['unit_tests_passed','pipeline_passed','report_passed']):
        raise ValueError('Local checks are incomplete')
    for name,digest in validation['source_hashes'].items():
        if sha(ROOT.parent/name)!=digest:
            raise ValueError('Changed after validation: '+name)
    out = a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'logs').mkdir()
    snapshot = out/'source'
    sources = [ROOT/name for name in ['src','scripts','configs','tests','vendor','slurm','requirements.txt',
               'docs/protocols/REUSE_CONFIRMATION_PROTOCOL.md','resources/reuse_confirmation_handoff.md','resources/reuse_loss_theorem.md']]
    sources += [ROOT.parent/name for name in ['AGENTS.md','CompositionalMVP/image_dsreg_adapter.py',
                'CompositionalMVP/vendor/dsreg','SIGReg/objective.py','SIGReg/sigreg_full_matrix.py']]
    for source in sources:
        dest = snapshot/source.relative_to(ROOT.parent)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if source.is_dir():
            shutil.copytree(source,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc','logs'))
        else:
            shutil.copy2(source,dest)
    shutil.copytree(checks,out/'setup_checks')
    save(out/'config.json',cfg)
    save(out/'source_manifest.json',{str(p.relative_to(snapshot)):sha(p) for p in snapshot.rglob('*') if p.is_file()})
    jobs = {}
    record = dict(config=cfg,jobs=jobs,output=str(out),source=str(snapshot),status='submitting',
                  source_manifest_sha256=sha(out/'source_manifest.json'))
    save(out/'submission.json',record)

    def submit(phase,stage,dependency=None):
        gpu = stage in TITLES
        key = phase+'_'+stage
        command = ['sbatch','--parsable','--kill-on-invalid-dep=yes','--job-name=reuse-'+key,
                   '--time='+str(cfg['slurm_minutes'][stage]),'--output='+str(out/'logs'/(key+'_%A_%a.log'))]
        if dependency:
            command += ['--dependency='+dependency]
        if gpu:
            command += ['--array=0-'+str(len(cfg[phase+'_seeds'])-1)+'%'+str(cfg['array_concurrency'])]
        script = 'reuse_confirmation.slurm' if gpu else 'reuse_confirmation_cpu.slurm'
        env = dict(os.environ,REPO_ROOT=str(snapshot),OUTPUT=str(out),STAGE=stage,PHASE=phase)
        result = subprocess.run(command+[str(snapshot/'Accessibility/slurm'/script)],env=env,check=True,capture_output=True,text=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise RuntimeError(result.stdout)
        jobs[key] = job
        save(out/'submission.json',record)
        print(key,job,flush=True)
        return job

    smoke = [submit('smoke',stage) for stage in TITLES]
    gate = submit('smoke','gate','afterok:'+':'.join(smoke))
    submit('smoke','report','afterany:'+':'.join(smoke))
    confirmation = [submit('confirmation',stage,'afterok:'+gate) for stage in TITLES]
    submit('confirmation','report','afterany:'+':'.join(confirmation))
    record['status'] = 'submitted'
    save(out/'submission.json',record)
    for title in TITLES.values():
        (ROOT/'docs/reports'/(title+'.md')).write_text('# '+title.replace('_',' ').title()+'\n\n'
            'Status: submitted; results are pending. Three-world implementation checks gate the prespecified '
            '24-world confirmation, without downstream-performance selection.\n\n'
            '[Protocol](../protocols/REUSE_CONFIRMATION_PROTOCOL.md) · '
            f'[Smoke report](../../results/reuse_confirmation_v1/smoke/{title}.md) · '
            f'[Confirmatory report](../../results/reuse_confirmation_v1/confirmation/{title}.md) · '
            '[Submission](../../results/reuse_confirmation_v1/submission.json).\n')


if __name__=='__main__':
    main()
