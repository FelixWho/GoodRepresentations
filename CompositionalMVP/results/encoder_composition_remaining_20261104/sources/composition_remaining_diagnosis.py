"""Longer training and matched nonmerging-structure diagnostics; same loss."""
import argparse
import concurrent.futures
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import composition_core as core
import composition_train as train
from composition_confidence_control import ConfidenceEncoder,controlled_logits

PERMUTATIONS=np.array(list(itertools.permutations(range(7))))

class PrototypeEncoder(core.VisualEncoder):
    def __init__(self,seed,prototypes,bijective=False):
        super().__init__(seed)
        del self.conv1,self.conv2,self.output
        self.register_buffer('prototypes',torch.as_tensor(prototypes).float().reshape(7,-1)/255)
        generator=torch.Generator().manual_seed(seed+3737)
        self.assignment=nn.Parameter(torch.randn(7,7,generator=generator)*.1)
        self.bijective=bijective

    def assignments(self):
        scores=controlled_logits(self.assignment)
        if self.bijective:
            detached=scores.detach().cpu().numpy()
            value=detached[np.arange(7)[None,:],PERMUTATIONS].sum(1)
            chosen=torch.from_numpy(PERMUTATIONS[int(value.argmax())].copy())
        else:chosen=scores.detach().argmax(-1)
        forced=2*F.one_hot(chosen,7).to(scores.dtype)
        # Identical bounded straight-through rule in the two structure controls.
        # Only the constraint on the hard forward assignment differs.
        return scores+(forced-scores).detach()

    def local_logits(self,patches):
        x=patches.flatten(1)
        distance=x.square().sum(1,keepdim=True)+self.prototypes.square().sum(1)[None,:]-2*x@self.prototypes.T
        index=distance.argmin(-1)
        return self.assignments()[index]


def build(world,seed,mode):
    if mode=='long':return ConfidenceEncoder(seed)
    corpus=core.PublicCorpus(Path(world)/'public_source.npz')
    prototypes=np.unique(corpus.groups[0].patches.reshape(-1,24,8),axis=0)
    if len(prototypes)!=7:raise ValueError('This finite renderer diagnostic requires seven observed patch classes')
    return PrototypeEncoder(seed,prototypes,mode=='bijective')


def configure(world,mode):
    original=train.implementation_digest
    train.implementation_digest=lambda:dict(**original(),**{
        'composition_remaining_diagnosis.py':train.file_digest(__file__),
        'composition_confidence_control.py':train.file_digest(Path(__file__).parent/'composition_confidence_control.py')})
    train.VisualEncoder=lambda seed:build(world,seed,mode)


def worker(world,run,seed,mode,parent=None):
    run=Path(run);run.mkdir(parents=True,exist_ok=True);configure(world,mode)
    cfg=train.Config(main_steps=6000 if mode=='long' else 3000)
    diagnostic_identity=dict(mode=mode,seed=seed,config=asdict(cfg),
        amendment_sha256=train.file_digest(__file__),world=str(Path(world).resolve()))
    if (run/'diagnostic_identity.json').exists():
        assert json.loads((run/'diagnostic_identity.json').read_text())==diagnostic_identity
    else:train.save_json(run/'diagnostic_identity.json',diagnostic_identity)
    if mode=='long' and not (run/'resume.pt').exists() and not (run/'training_complete.json').exists():
        parent=Path(parent);state=torch.load(parent/'pre_final.pt',weights_only=False)
        assert state['step']==4000 and state['config']==asdict(train.Config())
        origin=dict(parent_checkpoint=str(parent/'pre_final.pt'),parent_sha256=train.file_digest(parent/'pre_final.pt'),
            original_identity=state['identity'],continued_step=4000,
            model_optimizer_rng_preserved=True,discarded_nontraining_audit_probes=['1500','2999'])
        state['identity']=dict(config=asdict(cfg),condition='reuse',seed=seed,proposal_sha256=train.APPROVED_HASH,
            source_sha256=train.file_digest(Path(world)/'public_source.npz'),implementation=train.implementation_digest(),torch_version=str(torch.__version__))
        state['config']=asdict(cfg);state['audits']={'0':state['audits']['0']}
        train.save_checkpoint(run/'resume.pt',state);train.save_json(run/'continuation_origin.json',origin)
    train.run(world,run,seed,'reuse',cfg)


def grade(world,run,mode):
    import composition_grade as grader
    grader.VisualEncoder=lambda seed:build(world,seed,mode)
    grader.grade_run(world,run)


def campaign(original,parent,output,workers):
    original=Path(original).resolve();parent=Path(parent).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True);here=Path(__file__).resolve().parent
    accepted=json.loads((original/'ENCODER_COMPOSITION_IMPLEMENTATION_AUDIT.json').read_text())
    for name,digest in accepted['files'].items():assert train.file_digest(here/name)==digest
    assert json.loads((output/'preflight.json').read_text())['passed']
    # Start long jobs first; the two fast structure controls follow.
    jobs=[dict(mode=mode,world=w,seed=s) for mode in ('long','free','bijective') for w in range(3) for s in (17,29,43)]
    hashes={name:train.file_digest(here/name) for name in tuple(accepted['files'])+('composition_confidence_control.py','composition_remaining_diagnosis.py')}
    manifest=dict(original=str(original),parent=str(parent),jobs=jobs,workers=workers,files=hashes,
        protocol_sha256=train.file_digest(output/'PROTOCOL.md'))
    if (output/'manifest.json').exists():assert json.loads((output/'manifest.json').read_text())==manifest
    else:train.save_json(output/'manifest.json',manifest)
    (output/'sources').mkdir(exist_ok=True)
    for name in hashes:shutil.copy2(here/name,output/'sources'/name)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    states={f"{j['mode']}/{j['world']}/{j['seed']}":'queued' for j in jobs};start=time.monotonic();failures=[]
    def one(j):
        key=f"{j['mode']}/{j['world']}/{j['seed']}";world=original/f"world_{j['world']}"
        run=output/j['mode']/f"world_{j['world']}"/f"reuse_seed{j['seed']}";run.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,str(output/'sources'/'composition_remaining_diagnosis.py'),'--world',str(world),'--run',str(run),'--mode',j['mode']]
        with open(run/'worker.log','a') as stream:
            states[key]='training'
            subprocess.run(command+['--action','worker','--seed',str(j['seed']),'--parent',str(parent/f"world_{j['world']}"/f"reuse_seed{j['seed']}")],stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
            states[key]='grading'
            subprocess.run(command+['--action','grade'],stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
        states[key]='complete'
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(one,j):j for j in jobs}
        while pending:
            done,_=concurrent.futures.wait(pending,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                j=pending.pop(f)
                try:f.result();print(json.dumps(dict(completed=j)),flush=True)
                except Exception as e:
                    failures.append(dict(job=j,error=str(e)));states[f"{j['mode']}/{j['world']}/{j['seed']}"]='failed';print(json.dumps(failures[-1]),flush=True)
            train.save_json(output/'progress.json',dict(elapsed_seconds=time.monotonic()-start,states=states,failures=failures))
    if failures:raise RuntimeError(failures)
    train.save_json(output/'completion.json',dict(complete=True,runs=27,elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('worker','grade','campaign'),required=True)
    p.add_argument('--mode',choices=('long','free','bijective'));p.add_argument('--world');p.add_argument('--run');p.add_argument('--seed',type=int)
    p.add_argument('--original');p.add_argument('--parent');p.add_argument('--output');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='worker':worker(a.world,a.run,a.seed,a.mode,a.parent)
    elif a.action=='grade':grade(a.world,a.run,a.mode)
    else:campaign(a.original,a.parent,a.output,a.workers)
