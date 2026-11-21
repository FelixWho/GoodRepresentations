"""Source-only training worker for the approved encoder composition protocol."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass,asdict
from pathlib import Path
import numpy as np
import torch
from composition_core import (PublicCorpus,VisualEncoder,encode_batches,objective,
    root_loss,digest,reuse_update_audit,parameter_stats)

APPROVED_HASH='38b496c2ac874202894d4e87a3c1d690ea7527d93c9795493d60b836742ea6f3'

@dataclass(frozen=True)
class Config:
    warm_steps:int=1000
    main_steps:int=3000
    final_steps:int=250
    batch:int=64
    lr:float=.001
    inner_steps:int=4
    inner_lr:float=.1
    gradient_clip:float=5.

def save_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)

def save_checkpoint(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);os.replace(tmp,path)

def file_digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def implementation_digest():
    root=Path(__file__).parent
    return {name:file_digest(root/name) for name in ('composition_core.py','composition_train.py')}

def training_batches(corpus,rng,phase,step,cfg):
    if phase=='warm': return [corpus.batch(step%8,cfg.batch,rng)]
    if phase=='final': return [corpus.batch(j,40,rng) for j in range(8)]
    withheld=step%8;others=[i for i in range(8) if i!=withheld]
    supports=[corpus.batch(int(rng.choice(others)),cfg.batch,rng) for _ in range(4)]
    return supports+[corpus.batch(withheld,cfg.batch,rng)]

def run(world,output,seed,condition,cfg=Config()):
    if cfg.inner_steps!=4 or cfg.inner_lr!=.1:raise ValueError('Only approved four-step .1 inner optimizer is implemented')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled=False
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    finalfile=output/'final.pt'
    identity=dict(config=asdict(cfg),condition=condition,seed=seed,proposal_sha256=APPROVED_HASH,
                  source_sha256=file_digest(Path(world)/'public_source.npz'),implementation=implementation_digest(),
                  torch_version=str(torch.__version__))
    if (output/'training_complete.json').exists():
        previous=json.loads((output/'training_complete.json').read_text())
        if previous['identity']!=identity or previous['final_sha256']!=file_digest(finalfile):
            raise ValueError('Completed run identity/checkpoint changed')
        return
    corpus=PublicCorpus(Path(world)/'public_source.npz')
    model=VisualEncoder(seed);initial_digest=digest(model)
    opt=torch.optim.Adam(model.parameters(),lr=cfg.lr)
    rng=np.random.default_rng(90000+seed)
    global_step=0;elapsed=0.;examples=0;cnn_calls=0;table_passes=0
    audits={};trace=[]
    statefile=output/'resume.pt'
    if statefile.exists():
        state=torch.load(statefile,weights_only=False)
        if state['identity']!=identity:
            raise ValueError('Incompatible resume checkpoint')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['rng'];global_step=state['step'];elapsed=state['elapsed']
        examples=state['examples'];cnn_calls=state['cnn_calls'];table_passes=state['table_passes']
        audits=state['audits'];trace=state['trace']
    total=cfg.warm_steps+cfg.main_steps+cfg.final_steps
    start=time.monotonic()
    metadata=dict(condition=condition,seed=seed,config=asdict(cfg),proposal_sha256=APPROVED_HASH,
        identity=identity,
        initial_digest=initial_digest,parser=corpus.parser.as_json(),
        source_groups=[dict(hash=g.layout.hash,public_id=g.public_id,count=len(g.labels),
                           class_weights=g.class_weights.tolist(),layout=g.layout.as_json()) for g in corpus.groups],
        sampling='64 per homogeneous support/query batch; support layout uniform among seven others; warm64 cycled; final40 per each of8',
        augmentation='fresh independent integer block noise on pixel-derived patches, exact marginal of whole-image noise',
        root_naming=list(range(7)),num_threads=1,mkldnn=False)
    save_json(output/'training_manifest.json',metadata)
    def checkpoint():
        return dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,
                    step=global_step,elapsed=elapsed+time.monotonic()-start,examples=examples,
                    cnn_calls=cnn_calls,table_passes=table_passes,audits=audits,trace=trace,
                    config=asdict(cfg),condition=condition,seed=seed,parser=corpus.parser.as_json(),
                    identity=identity,
                    proposal_sha256=APPROVED_HASH,model_digest=digest(model))
    for absolute in range(global_step,total):
        if absolute<cfg.warm_steps: phase='warm';step=absolute
        elif absolute<cfg.warm_steps+cfg.main_steps: phase='main';step=absolute-cfg.warm_steps
        else: phase='final';step=absolute-cfg.warm_steps-cfg.main_steps
        batches=training_batches(corpus,rng,phase,step,cfg)
        if phase=='main' and step in (0,cfg.main_steps//2,cfg.main_steps-1):
            audits[str(step)]=reuse_update_audit(model,batches)
            save_json(output/'reuse_gradient_audit.json',audits)
        encoded=encode_batches(model,batches)
        if phase=='main':loss,ordinary,reuse=objective(model,encoded,condition)
        else:
            ordinary=torch.stack([root_loss(model,b) for b in encoded]).mean()
            loss=ordinary;reuse=None
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.gradient_clip))
        if not torch.isfinite(loss) or not np.isfinite(norm): raise FloatingPointError('Nonfinite training; no repair')
        opt.step();global_step=absolute+1
        examples+=sum(len(b.labels) for b in batches);cnn_calls+=1
        table_passes+=len(batches)+(5 if phase=='main' and condition!='ordinary' else 0)
        if step%100==0 or absolute==total-1:
            row=dict(step=global_step,phase=phase,phase_step=step,loss=float(loss.detach()),
                     ordinary=float(ordinary.detach()),reuse=None if reuse is None else float(reuse.detach()),
                     gradient_norm=norm,elapsed_seconds=elapsed+time.monotonic()-start,
                     examples=examples,cnn_forward_calls=cnn_calls,table_forward_layout_calls=table_passes)
            row.update(outer_backward_calls=global_step,
                inner_gradient_calls=4*min(max(global_step-cfg.warm_steps,0),cfg.main_steps) if condition!='ordinary' else 0,
                diagnostic_outer_backward_calls=2*len(audits),diagnostic_inner_gradient_calls=8*len(audits))
            trace.append(row);save_json(output/'progress.json',row)
            print(json.dumps(row),flush=True)
        if global_step==cfg.warm_steps+cfg.main_steps:
            save_checkpoint(output/'pre_final.pt',checkpoint())
        if global_step%250==0: save_checkpoint(statefile,checkpoint())
    model.eval()
    final=checkpoint();save_checkpoint(finalfile,final)
    save_json(output/'trace.json',trace);save_json(output/'reuse_gradient_audit.json',audits)
    save_json(output/'training_complete.json',dict(condition=condition,seed=seed,steps=global_step,
        model_digest=digest(model),examples=examples,cnn_forward_calls=cnn_calls,
        table_forward_layout_calls=table_passes,elapsed_seconds=final['elapsed'],proposal_sha256=APPROVED_HASH,
        identity=identity,final_sha256=file_digest(finalfile),outer_backward_calls=global_step,
        inner_gradient_calls=4*cfg.main_steps if condition!='ordinary' else 0,
        diagnostic_outer_backward_calls=2*len(audits),diagnostic_inner_gradient_calls=8*len(audits)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',required=True);p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--condition',choices=['reuse','ordinary','blocked'],required=True)
    args=p.parse_args();run(args.world,args.output,args.seed,args.condition)
