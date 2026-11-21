"""Confidence-control amendment; original source, objective and budget unchanged."""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
import composition_core as core
import composition_train as train

RADIUS=2.

def controlled_logits(raw):
    centered=raw-raw.mean(-1,keepdim=True)
    denominator=(centered.square().sum(-1,keepdim=True)/RADIUS**2).clamp_min(1).sqrt()
    return centered/denominator


class ConfidenceEncoder(core.VisualEncoder):
    def local_logits(self,patches):
        raw=super().local_logits(patches)
        bounded=controlled_logits(raw)
        # Verify the promised hard-forward equivalence on every actual batch,
        # including all full-image grading calls. Catch even rounding ties.
        if not torch.equal(raw.argmax(-1),bounded.argmax(-1)):
            raise AssertionError('Numerical normalization changed a hard code')
        if float(bounded.detach().norm(dim=-1).max())>RADIUS+1e-5:
            raise AssertionError('Confidence bound violated')
        self.last_raw=raw.detach();self.last_bounded=bounded.detach()
        return bounded


def worker(world,run,seed):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    original_digest=train.implementation_digest
    train.implementation_digest=lambda:dict(**original_digest(),
        composition_confidence_control_py=train.file_digest(__file__))
    train.VisualEncoder=ConfidenceEncoder
    original_encode=train.encode_batches
    count=0
    def encode(model,batches):
        nonlocal count
        result=original_encode(model,batches);count+=1
        if count%100==1 or count==4250:
            raw=model.last_raw;bounded=model.last_bounded
            centered=raw-raw.mean(-1,keepdim=True)
            p=bounded.softmax(-1)
            record=dict(local_call=count,raw_centered_norm_median=float(centered.norm(dim=-1).median()),
                raw_centered_norm_max=float(centered.norm(dim=-1).max()),
                bounded_norm_max=float(bounded.norm(dim=-1).max()),
                peak_probability_max=float(p.max(-1).values.max()),
                peak_probability_median=float(p.max(-1).values.median()))
            with open(run/'confidence_trace.jsonl','a') as stream:stream.write(json.dumps(record)+'\n')
        return result
    train.encode_batches=encode
    train.run(world,run,seed,'reuse')


def grade(world,run):
    import composition_grade as grader
    grader.VisualEncoder=ConfidenceEncoder
    grader.grade_run(world,run)
    train.save_json(Path(run)/'confidence_grading_identity.json',dict(
        amendment_sha256=train.file_digest(__file__),checkpoint_sha256=train.file_digest(Path(run)/'final.pt'),
        forward_code_equivalence_checked_on_every_grading_call=True))


def campaign(original,output,workers):
    original=Path(original).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    accepted=json.loads((original/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    for name,sha in accepted['files'].items():
        assert train.file_digest(here/name)==sha
    assert json.loads((output/'preflight.json').read_text())['passed']
    jobs=[dict(world=w,seed=s) for w in range(3) for s in (17,29,43)]
    manifest=dict(original=str(original),jobs=jobs,condition='reuse',radius=RADIUS,
        config=train.Config().__dict__,workers=workers,
        amendment_sha256=train.file_digest(__file__),original_implementation=accepted['files'],
        source_data=[train.file_digest(original/f'world_{w}'/'public_source.npz') for w in range(3)],
        objective='Unchanged original equally weighted ordinary and reuse loss; leaf score parameterization only.',
        protocol_sha256=train.file_digest(output/'PROTOCOL.md'))
    if (output/'manifest.json').exists():assert json.loads((output/'manifest.json').read_text())==manifest
    else:train.save_json(output/'manifest.json',manifest)
    sources=output/'sources';sources.mkdir(exist_ok=True)
    for name in tuple(accepted['files'])+('composition_confidence_control.py',):shutil.copy2(here/name,sources/name)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    start=time.monotonic();states={f"{j['world']}/{j['seed']}":'queued' for j in jobs}
    def one(job):
        world=original/f"world_{job['world']}";run=output/f"world_{job['world']}"/f"reuse_seed{job['seed']}"
        run.mkdir(parents=True,exist_ok=True);key=f"{job['world']}/{job['seed']}"
        command=[sys.executable,str(sources/'composition_confidence_control.py'),'--world',str(world),'--run',str(run)]
        with open(run/'worker.log','a') as stream:
            states[key]='training'
            subprocess.run(command+['--mode','worker','--seed',str(job['seed'])],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            states[key]='grading'
            subprocess.run(command+['--mode','grade'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        states[key]='complete';return job
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(one,j):j for j in jobs}
        while pending:
            done,_=concurrent.futures.wait(pending,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                job=pending.pop(f)
                try:f.result();print(json.dumps(dict(completed=job)),flush=True)
                except Exception as e:
                    states[f"{job['world']}/{job['seed']}"]='failed';failures.append(dict(job=job,error=str(e)))
                    print(json.dumps(failures[-1]),flush=True)
            train.save_json(output/'progress.json',dict(elapsed_seconds=time.monotonic()-start,states=states,failures=failures))
    if failures:raise RuntimeError(failures)
    train.save_json(output/'completion.json',dict(complete=True,runs=9,elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('worker','grade','campaign'),required=True)
    p.add_argument('--world');p.add_argument('--run');p.add_argument('--seed',type=int)
    p.add_argument('--original');p.add_argument('--output');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.mode=='worker':worker(a.world,a.run,a.seed)
    elif a.mode=='grade':grade(a.world,a.run)
    else:campaign(a.original,a.output,a.workers)
