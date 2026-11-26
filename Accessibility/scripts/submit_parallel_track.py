"""Freeze and submit one tested track without waiting for lower-priority work."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, read_json, save, sha
from report_parallel_tracks import TITLES


def submit_synthesis(root):
    records = {track:read_json(root/track/'submission.json') for track in TITLES}
    source = records['D5']['source']
    dependency = 'afterany:'+':'.join(r['jobs']['confirmation_report'] for r in records.values())
    env = dict(os.environ,REPO_ROOT=source,OUTPUT=str(root),TRACK='D5',PHASE='confirmation',MODE='synthesis')
    result = subprocess.run(['sbatch','--parsable','--job-name=parallel-synthesis','--time=3',
        '--dependency='+dependency,'--output='+str(root/'synthesis_%j.log'),
        str(Path(source)/'Accessibility/slurm/parallel_track_cpu.slurm')],env=env,check=True,capture_output=True,text=True)
    identifier = result.stdout.strip().split(';')[0]
    if not identifier.isdigit():
        raise ValueError(result.stdout)
    save(root/'synthesis_submission.json',dict(job=identifier,dependency=dependency,source=source))
    (ROOT/'docs/reports/COMPOSITIONALITY_RESEARCH_SYNTHESIS.md').write_text('# Compositionality research synthesis\n\n'
        'Status: submitted; independent track results pending.\n\n'
        '[Protocol](../protocols/PARALLEL_TRACKS_PROTOCOL.md) · '
        '[Synthesis](../../results/parallel_tracks_v1/COMPOSITIONALITY_RESEARCH_SYNTHESIS.md).\n')
    print('synthesis',identifier,flush=True)


def submit(root,track):
    config = read_json(ROOT/'configs/parallel_tracks.json')
    cfg = config[track]
    root.mkdir(parents=True,exist_ok=True)
    save(root/'config.json',config)
    out = root/track
    snapshot = out/'source'
    snapshot.mkdir(parents=True,exist_ok=False)
    (out/'logs').mkdir()
    for name in ['src','scripts','configs','slurm','tests']:
        shutil.copytree(ROOT/name,snapshot/'Accessibility'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for file in ['AGENTS.md','CompositionalMVP/image_dsreg_adapter.py','Accessibility/docs/protocols/PARALLEL_TRACKS_PROTOCOL.md',
                 'Accessibility/resources/parallel_tracks_handoff.md','Accessibility/resources/reuse_loss_theorem.md']:
        destination = snapshot/file
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT.parent/file,destination)
    shutil.copytree(ROOT.parent/'CompositionalMVP/vendor/dsreg',snapshot/'CompositionalMVP/vendor/dsreg',
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save(out/'source_manifest.json',{str(p.relative_to(snapshot)):sha(p) for p in snapshot.rglob('*') if p.is_file()})
    jobs = {}
    def job(phase,mode,dependency=None):
        worker = mode=='run'
        gpu = worker and cfg.get('gpu',True)
        command = ['sbatch','--parsable','--kill-on-invalid-dep=yes','--job-name='+track+'-'+phase+'-'+mode,
                   '--time='+str(cfg['minutes'] if worker else 3),
                   '--output='+str(out/'logs'/(phase+'_'+mode+'_%A_%a.log'))]
        if worker:
            command += ['--array=0-'+str(len(cfg[phase+'_seeds'])-1)+'%'+str(cfg['concurrency'])]
            if not gpu:
                command += ['--cpus-per-task=4','--mem=32G']
        if dependency:
            command += ['--dependency='+dependency]
        script = 'parallel_track.slurm' if gpu else 'parallel_track_cpu.slurm'
        env = dict(os.environ,REPO_ROOT=str(snapshot),OUTPUT=str(root),TRACK=track,PHASE=phase,MODE=mode)
        result = subprocess.run(command+[str(snapshot/'Accessibility/slurm'/script)],env=env,
                                check=True,capture_output=True,text=True)
        identifier = result.stdout.strip().split(';')[0]
        if not identifier.isdigit():
            raise ValueError(result.stdout)
        jobs[phase+'_'+mode] = identifier
        save(out/'submission.json',dict(config=cfg,jobs=jobs,source=str(snapshot)))
        print(track,phase,mode,identifier,flush=True)
        return identifier
    smoke = job('smoke','run')
    gate = job('smoke','gate','afterok:'+smoke)
    job('smoke','report','afterany:'+smoke)
    confirmation = job('confirmation','run','afterok:'+gate)
    job('confirmation','report','afterany:'+confirmation)
    title = TITLES[track]
    (ROOT/'docs/reports'/(title+'.md')).write_text('# '+title.replace('_',' ').title()+'\n\nStatus: submitted; no results claimed.\n\n'
        f'[Protocol](../protocols/PARALLEL_TRACKS_PROTOCOL.md) · [Report](../../results/parallel_tracks_v1/{track}/confirmation/{title}.md) · '
        f'[Submission](../../results/parallel_tracks_v1/{track}/submission.json).\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track',choices=list(TITLES))
    p.add_argument('--synthesis',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results/parallel_tracks_v1')
    a = p.parse_args()
    if a.synthesis:
        submit_synthesis(a.output.resolve())
    elif a.track:
        submit(a.output.resolve(),a.track)
    else:
        p.error('Choose --track or --synthesis')
