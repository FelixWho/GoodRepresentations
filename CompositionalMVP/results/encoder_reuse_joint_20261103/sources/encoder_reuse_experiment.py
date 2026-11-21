"""Approved image encoder experiment, with independent acceptance before training.

prepare is the private simulator stage. Every other stage reads public data
only. The private grader/oracle is a separate executable, run after main freeze.
"""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import time
import traceback
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
from encoder_reuse_core import (Config, Mechanisms, digest, bank_for, episode_indices,
    choose_routes, mechanism_query_loss, quadratic_query_loss, quadratic_features,
    ridge_coefficients, source_score, fit_probe, evaluate, fit_scratch)
from image_dsreg_mvp import ImageEncoder, GaussianPenalty, objective, estimate_dimension
from image_dsreg_adapter import fit_from_images

HERE=Path(__file__).resolve().parent
APPROVED='071cbd71392650f4dc130318b179945bae8a42e82cda3c24ccbe2a0b8e4a9ef6'
ARMS=('image_only','independent','quadratic','reuse','shuffled')
BASES=('standardized','whitened','dsreg')
SOURCES=('encoder_reuse_core.py','encoder_reuse_data.py','encoder_reuse_experiment.py',
         'encoder_reuse_grade.py','image_dsreg_mvp.py','image_dsreg_adapter.py',
         'image_reuse_engine.py','grade_image_dsreg_mvp.py')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)); os.replace(temp,path)


def save_torch(path,value):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temp); os.replace(temp,path)


def public(path):
    return np.load(Path(path)/'observations.npz',allow_pickle=False)


def config_for(root): return Config(**json.loads((Path(root)/'manifest.json').read_text())['config'])


def verify_sources(root,acceptance=False):
    m=json.loads((Path(root)/'manifest.json').read_text())
    for name,expected in m['source_sha256'].items():
        assert sha(HERE/name)==expected, f'Prepared source changed: {name}'
    for name,expected in m.get('vendor_sha256',{}).items():
        assert sha(HERE/'vendor'/'dsreg'/name)==expected,f'Pinned upstream source changed: {name}'
    assert sha(HERE/'ENCODER_REUSE_PROPOSAL.md')==APPROVED
    if acceptance:
        a=json.loads((HERE/'encoder_reuse_implementation_acceptance.json').read_text())
        assert a['accepted'] and a['proposal_sha256']==APPROVED
        for name,expected in a['learner_source_sha256'].items():
            assert sha(HERE/name)==expected, f'Accepted source changed: {name}'


class CalibratedEncoder(nn.Module):
    def __init__(self,width,mean,std):
        super().__init__()
        self.body=ImageEncoder(576,width,mean,std)
        self.register_buffer('output_mean',torch.zeros(width))
        self.register_buffer('output_std',torch.ones(width))

    def forward(self,x):
        return (self.body(x)-self.output_mean)/self.output_std


@torch.no_grad()
def encode(model,images):
    return torch.cat([model(torch.as_tensor(images[i:i+512],dtype=torch.float32))
                      for i in range(0,len(images),512)]).numpy()


def load_encoder(file):
    p=torch.load(file,weights_only=False,map_location='cpu')
    model=CalibratedEncoder(p['width'],p['pixel_mean'],p['pixel_std'])
    model.load_state_dict(p['encoder'])
    return model,p


def load_tasks(ds,split,mu,sd):
    return [(torch.as_tensor(ds[f'source_{j:02d}_{split}_images']),
             (torch.as_tensor(ds[f'source_{j:02d}_{split}_outcomes'])-mu)/sd) for j in range(6)]


def source_task_loss(encoder,libraries,tasks,indices,routes,arm,config=Config()):
    """The actual runner's differentiable image-to-query-loss path."""
    qimages=torch.cat([x[q] for (x,_),(_,q) in zip(tasks,indices)])
    if arm=='image_only':
        with torch.no_grad(): codes=encoder(qimages)
    else:
        codes=encoder(qimages)
    qc=codes.reshape(6,config.query,-1)
    qy=torch.stack([y[q] for (_,y),(_,q) in zip(tasks,indices)])
    if arm=='quadratic':
        si=torch.cat([x[s] for (x,_),(s,_) in zip(tasks,indices)])
        sc=encoder(si).reshape(6,config.support,-1)
        sy=torch.stack([y[s] for (_,y),(s,_) in zip(tasks,indices)])
        return quadratic_query_loss(sc,sy,qc,qy,config.ridge)
    return mechanism_query_loss(libraries,qc,qy,routes),None


@torch.no_grad()
def image_episodes(model,tasks,indices):
    sx=encode(model,torch.cat([x[s] for (x,_),(s,_) in zip(tasks,indices)]))
    qx=encode(model,torch.cat([x[q] for (x,_),(_,q) in zip(tasks,indices)]))
    ns,nq=len(indices[0][0]),len(indices[0][1])
    sx=torch.tensor(sx).reshape(6,ns,-1); qx=torch.tensor(qx).reshape(6,nq,-1)
    return [(sx[i],y[s],qx[i],y[q]) for i,((_,y),(s,q)) in enumerate(zip(tasks,indices))]


def gradient_record(base,task,encoder,step):
    named=list(encoder.named_parameters()); params=[p for _,p in named]
    bg=torch.autograd.grad(base,params,retain_graph=True,allow_unused=True)
    tg=torch.autograd.grad(task,params,retain_graph=True,allow_unused=True)
    b=torch.cat([(torch.zeros_like(p) if v is None else v).flatten() for p,v in zip(params,bg)])
    t=torch.cat([(torch.zeros_like(p) if v is None else v).flatten() for p,v in zip(params,tg)])
    bn,tn=float(b.norm()),float(t.norm())
    row=dict(step=step,base_norm=bn,task_norm=tn,ratio=tn/max(bn,1e-30),
             cosine=float(b@t)/max(bn*tn,1e-30),layers={})
    for layer in sorted({n.rsplit('.',1)[0] for n,_ in named}):
        ids=[i for i,(n,_) in enumerate(named) if n.rsplit('.',1)[0]==layer]
        row['layers'][layer]=dict(base_norm=float(torch.cat([torch.zeros_like(params[i]).flatten() if bg[i] is None else bg[i].flatten() for i in ids]).norm()),
                                 task_norm=float(torch.cat([torch.zeros_like(params[i]).flatten() if tg[i] is None else tg[i].flatten() for i in ids]).norm()))
    return row


@torch.no_grad()
def validation(model,libraries,bank,val_tasks,val_ids,pair_a,pair_b,penalty,config,arm):
    ep=image_episodes(model,val_tasks,val_ids)
    if arm=='quadratic':
        values=[]
        for sx,sy,qx,qy in ep:
            loss,_=quadratic_query_loss(sx,sy,qx,qy,config.ridge)
            values.append(float(loss/qy.var(unbiased=False).clamp_min(1e-12)))
        score=float(np.mean(values))
    else: score=source_score(libraries,bank,ep)
    g=torch.Generator().manual_seed(903)
    directions=torch.randn(len(model.output_mean),256,generator=g); directions/=directions.norm(dim=0,keepdim=True)
    vals=[objective(model,pair_a[i:i+256],pair_b[i:i+256],penalty,directions)[0] for i in range(0,len(pair_a),256)]
    return dict(source_validation_nmse=score,base_validation_loss=float(torch.stack(vals).mean()))


def warm_job(root,world,seed):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    root=Path(root); path=root/world; file=path/f'warm_seed{seed}.pt'
    verify_sources(root,True)
    if file.exists(): return
    cfg=config_for(root)
    rank=json.loads((path/'dimension.json').read_text()); width=rank['dimension']
    with public(path) as ds:
        a,b=[torch.tensor(ds[f'train_{v}']) for v in ('a','b')]
        mean=float(torch.stack((a.mean(),b.mean())).mean())
        std=float(torch.cat((a.flatten(),b.flatten())).std(unbiased=False))
        calibration=ds['calibration']
    torch.manual_seed(seed)
    model=CalibratedEncoder(width,mean,std)
    opt=torch.optim.Adam(model.parameters(),lr=cfg.warm_lr)
    penalty=GaussianPenalty(); g=torch.Generator().manual_seed(30000+seed)
    started=time.monotonic(); history=[]
    for step in range(cfg.warm_steps):
        ids=torch.randint(len(a),(cfg.base_batch,),generator=g)
        directions=torch.randn(width,64,generator=g); directions/=directions.norm(dim=0,keepdim=True)
        loss,_,_=objective(model,a[ids],b[ids],penalty,directions)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),cfg.gradient_clip);opt.step()
        if (step+1)%500==0: history.append(dict(step=step+1,base_loss=float(loss.detach())))
    h=encode(model,calibration)
    with torch.no_grad():
        model.output_mean.copy_(torch.tensor(h.mean(0)))
        model.output_std.copy_(torch.tensor(np.sqrt(np.maximum(h.var(0),1e-6))))
    payload=dict(encoder=model.state_dict(),width=width,pixel_mean=mean,pixel_std=std,
                 seed=seed,stage='warmup',config=asdict(cfg),history=history,
                 warmup_calibration_mean=h.mean(0).tolist(),warmup_calibration_variance=h.var(0).tolist(),
                 fixed_final_step=cfg.warm_steps,elapsed_seconds=time.monotonic()-started,encoder_hash=digest(model))
    save_torch(file,payload)
    print(f'{world} seed{seed} warm-up complete ({payload["elapsed_seconds"]:.1f}s)',flush=True)


def train_job(root,world,seed,arm):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    root=Path(root);path=root/world;stem=f'{arm}_seed{seed}'
    verify_sources(root,True)
    if (path/f'{stem}.pt').exists(): return
    cfg=config_for(root); model,p=load_encoder(path/f'warm_seed{seed}.pt')
    start_hash=digest(model)
    with public(path) as ds:
        a,b=[torch.tensor(ds[f'train_{v}']) for v in ('a','b')]
        va,vb=[torch.tensor(ds[f'val_{v}']) for v in ('a','b')]
        pooled=np.concatenate([ds[f'source_{j:02d}_train_outcomes'] for j in range(6)])
        mu,sd=float(pooled.mean()),float(pooled.std())
        train=load_tasks(ds,'train',mu,sd); val=load_tasks(ds,'val',mu,sd)
    if arm=='shuffled':
        rng=np.random.default_rng(90000+seed)
        train=[(x,y[rng.permutation(len(y))]) for x,y in train]
        val=[(x,y[rng.permutation(len(y))]) for x,y in val]
    libraries=nn.ModuleList([] if arm=='quadratic' else [Mechanisms(20000+seed) for _ in range(6 if arm=='independent' else 1)])
    eopt=torch.optim.Adam(model.parameters(),lr=cfg.encoder_lr)
    mopt=None if arm=='quadratic' else torch.optim.Adam(libraries.parameters(),lr=cfg.mechanism_lr)
    bank=bank_for(p['width']); penalty=GaussianPenalty()
    bg=torch.Generator().manual_seed(1030000+seed) # disjoint source-phase image stream
    sg=torch.Generator().manual_seed(60000+seed)
    vg=torch.Generator().manual_seed(60000+seed+17)
    vi=episode_indices(val,vg,cfg)
    history=[]; gradients=[]; active=None; started=time.monotonic(); cpu_start=time.process_time()
    # Counts support transparent encoder FLOP estimates; head work is additional.
    counts=dict(forward_rows=0,backward_rows=0,diagnostic_backward_rows=0,route_candidate_predictions=0,
                mechanism_forward_scalar_flop_estimate=0,mechanism_backward_scalar_flop_estimate=0,
                ridge_matmul_solve_flop_estimate=0)
    program_cost=lambda p:4 if p.calls==0 else 12 if p.calls==1 else 20
    route_flops=sum(program_cost(p)+3 for p in bank.programs) # prediction plus squared-error reduction
    for step in range(cfg.source_steps):
        if step%cfg.block==0:
            indices=episode_indices(train,sg,cfg)
            if arm!='quadratic':
                episodes=image_episodes(model,train,indices)
                active=choose_routes(libraries,bank,episodes,step,cfg.source_steps,cfg)
                counts['forward_rows']+=6*(cfg.support+cfg.query)
                counts['route_candidate_predictions']+=6*cfg.support*len(bank.programs)
                counts['mechanism_forward_scalar_flop_estimate']+=6*cfg.support*route_flops
        ids=torch.randint(len(a),(cfg.base_batch,),generator=bg)
        directions=torch.randn(p['width'],64,generator=bg);directions/=directions.norm(dim=0,keepdim=True)
        base,_,_=objective(model,a[ids],b[ids],penalty,directions)
        task,_=source_task_loss(model,libraries,train,indices,active,arm,cfg)
        counts['forward_rows']+=2*cfg.base_batch+6*cfg.query+(6*cfg.support if arm=='quadratic' else 0)
        counts['backward_rows']+=2*cfg.base_batch+(0 if arm=='image_only' else 6*cfg.query+(6*cfg.support if arm=='quadratic' else 0))
        if not torch.isfinite(base+task): raise FloatingPointError(f'Nonfinite source loss {world}/{stem}/{step}')
        eopt.zero_grad()
        if mopt: mopt.zero_grad()
        log_grad=(step<1000 or step>=cfg.source_steps-1000)
        if log_grad:
            gradients.append(gradient_record(base,task,model,step+1))
            counts['diagnostic_backward_rows']+=2*cfg.base_batch+(0 if arm=='image_only' else 6*cfg.query+(6*cfg.support if arm=='quadratic' else 0))
        if arm!='quadratic':
            work=cfg.query*sum(sum(program_cost(p) for p in b.programs) for b,_,_ in active)
            counts['mechanism_forward_scalar_flop_estimate']+=work
            counts['mechanism_backward_scalar_flop_estimate']+=2*work*(2 if log_grad else 1)
        else:
            features=1+p['width']+p['width']*(p['width']+1)//2
            work=6*(2*cfg.support*features**2+2*cfg.support*features+2*features**3/3+2*cfg.query*features)
            counts['ridge_matmul_solve_flop_estimate']+=work*(3 if log_grad else 2)
        loss=base+cfg.task_weight*task
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),cfg.gradient_clip)
        if mopt: nn.utils.clip_grad_norm_(libraries.parameters(),cfg.gradient_clip)
        eopt.step()
        if mopt: mopt.step()
        if (step+1)%1000==0 or step+1==cfg.source_steps:
            row=dict(step=step+1,base_training_loss=float(base.detach()),task_training_mse=float(task.detach()))
            if (step+1)%2000==0 or step+1==cfg.source_steps:
                row.update(validation(model,libraries,bank,val,vi,va,vb,penalty,cfg,arm))
            history.append(row)
            write_json(path/f'{stem}_progress.json',dict(world=world,seed=seed,arm=arm,history=history,
                        elapsed_seconds=time.monotonic()-started))
    if arm=='quadratic':
        with torch.no_grad():
            sx=torch.stack([model(x[s]) for (x,_),(s,_) in zip(train,indices)])
            sy=torch.stack([y[s] for (_,y),(s,_) in zip(train,indices)])
            last_heads=ridge_coefficients(quadratic_features(sx),sy,cfg.ridge).cpu()
    else: last_heads=None
    payload={**p,'encoder':model.state_dict(),'libraries':[m.state_dict() for m in libraries],
             'library_descriptions':[m.describe() for m in libraries], 'arm':arm,'stage':'source',
             'outcome_mean':mu,'outcome_std':sd,'config':asdict(cfg),'history':history,
             'warm_encoder_hash':start_hash,'encoder_hash':digest(model),'fixed_final_step':cfg.source_steps,
             'quadratic_last_heads':last_heads,'last_support_indices':[s.tolist() for s,_ in indices],
             'elapsed_seconds':time.monotonic()-started,'cpu_seconds':time.process_time()-cpu_start,
             'work_counts':counts,'gradient_records':gradients,
             'encoder_reuse_gradient_enabled':arm!='image_only','feature_batch_normalization':False}
    # Dense-layer multiply-add estimate; excludes pointwise/head/eigensolve work.
    linear_weights=sum(m.weight.numel() for m in model.modules() if isinstance(m,nn.Linear))
    payload['encoder_matmul_flop_estimate']=2*linear_weights*(counts['forward_rows']+2*(counts['backward_rows']+counts['diagnostic_backward_rows']))
    payload['estimated_accounted_flops']=payload['encoder_matmul_flop_estimate']+sum(counts[k] for k in
        ('mechanism_forward_scalar_flop_estimate','mechanism_backward_scalar_flop_estimate','ridge_matmul_solve_flop_estimate'))
    payload['flop_estimate_scope']='Analytical dense encoder and binary/ridge arithmetic estimate incl diagnostic backwards; not exact hardware FLOPs. Excludes Gaussian-penalty trigonometry, sorting, validation and statistics. CPU/wall time and raw row/route counts are also logged.'
    save_torch(path/f'{stem}.pt',payload)
    write_json(path/f'{stem}_training.json',{k:v for k,v in payload.items() if k not in ('encoder','libraries','quadratic_last_heads')})
    print(f'{world}/{stem}: final source {history[-1].get("source_validation_nmse"):.4f}, {payload["elapsed_seconds"]:.1f}s',flush=True)


def encode_job(root,world,seed,arm):
    torch.set_num_threads(1);root=Path(root);path=root/world;stem=f'{arm}_seed{seed}'
    verify_sources(root)
    out=path/f'{stem}_codes.npz'
    marker=path/f'{stem}_encoding.json'
    if marker.exists():
        done=json.loads(marker.read_text())
        assert sha(path/f'{stem}.pt')==done['checkpoint_sha256']
        assert sha(out)==done['codes_sha256']
        assert sha(path/f'{stem}_transforms.pt')==done['transforms_sha256']
        return
    model,p=load_encoder(path/f'{stem}.pt');model.eval().requires_grad_(False)
    before=digest(model)
    with public(path) as ds:
        keys=[k for k in ds.files if k.endswith('_images') or k in ('train_a','val_a','test','calibration')]
        raw={k:encode(model,ds[k]) for k in keys}
        hc=raw['calibration'];mu=hc.mean(0);var=hc.var(0,ddof=1)
        fit=fit_from_images(hc,ds['calibration'].reshape(len(hc),-1),seed=40000+seed,
             n_anchors=256,k=128,ridge=.001,steps=1000,restarts=8,num_threads=1)
        rng=np.random.default_rng(50000+seed)
        for k in [q for q in keys if q=='test' or q.startswith('target_')]:
            noise=.002*rng.normal(size=ds[k].shape)
            raw[k+'_noisy']=encode(model,(ds[k]+noise).astype(np.float32))
    codes={}
    for k,x in raw.items():
        codes[k+'_training']=x
        codes[k+'_standardized']=(x-mu)/np.sqrt(np.maximum(var,1e-6))
        codes[k+'_whitened']=(x-fit.mean.numpy())@fit.whitening.numpy()
        codes[k+'_dsreg']=fit.transform(x).numpy()
    np.savez(out,**codes)
    save_torch(path/f'{stem}_transforms.pt',dict(axis_mean=mu,axis_variance=var,dsreg=fit.state_dict()))
    assert digest(model)==before
    write_json(path/f'{stem}_encoding.json',dict(checkpoint_sha256=sha(path/f'{stem}.pt'),codes_sha256=sha(out),
        transforms_sha256=sha(path/f'{stem}_transforms.pt'),
        encoder_hash=before,encoder_frozen=True,dsreg=fit.info,variance_floor_active=bool(np.any(var<1e-6)),
        calibration_rows=4096,used_factor_labels=False,bases=['training',*BASES]))


def code_tasks(path,codes,seed,arm,basis):
    with public(path) as ds:
        pooled=np.concatenate([ds[f'source_{j:02d}_train_outcomes'] for j in range(6)])
        mu,sd=float(pooled.mean()),float(pooled.std())
        src=[]
        for split in ('train','val'):
            src.append([(torch.tensor(codes[f'source_{j:02d}_{split}_images_{basis}']),
                         (torch.tensor(ds[f'source_{j:02d}_{split}_outcomes'])-mu)/sd) for j in range(6)])
        keys=sorted(k for k in ds.files if k.startswith('target_') and k.endswith('_images'))
        targets=[(torch.tensor(codes[k+'_'+basis]),(torch.tensor(ds[k.replace('_images','_outcomes')])-mu)/sd) for k in keys]
        noisy=[torch.tensor(codes[k+'_noisy_'+basis]) for k in keys]
    return src[0],src[1],targets,noisy,mu,sd


def probe_job(root,world,seed,arm,basis):
    torch.set_num_threads(1);root=Path(root);path=root/world;stem=f'{arm}_seed{seed}'
    verify_sources(root)
    name=stem+'_'+basis+'_probe'
    if (path/f'{name}.json').exists():
        done=json.loads((path/f'{name}.json').read_text())
        for q,h in done['inputs_sha256'].items():assert sha(path/q)==h
        assert sha(path/f'{name}.pt')==done['library_checkpoint_sha256']
        assert sha(path/f'{name}_predictions.npz')==done['predictions_sha256']
        return
    hashes={q:sha(path/q) for q in (f'{stem}.pt',f'{stem}_codes.npz')}
    with np.load(path/f'{stem}_codes.npz') as codes:
        train,val,targets,noisy,mu,sd=code_tasks(path,codes,seed,arm,basis)
        calibration=codes['calibration_'+basis].copy()
    model,fit=fit_probe(train,val,80000+seed,config_for(root))
    result,predictions=evaluate(model,targets,calibration,70000+seed,noisy=noisy)
    save_torch(path/f'{name}.pt',dict(model=model.state_dict(),fit=fit,outcome_mean=mu,outcome_std=sd))
    np.savez_compressed(path/f'{name}_predictions.npz',**predictions)
    result.update(world=world,seed=seed,arm=arm,basis=basis,fit=fit,inputs_sha256=hashes,
                  library_checkpoint_sha256=sha(path/f'{name}.pt'),predictions_sha256=sha(path/f'{name}_predictions.npz'),
                  output_units='global source standardized; NMSE invariant',outcome_mean=mu,outcome_std=sd)
    for q,h in hashes.items():assert sha(path/q)==h
    write_json(path/f'{name}.json',result)
    print(f'{world}/{name} complete',flush=True)


def operational_job(root,world,seed,arm):
    torch.set_num_threads(1);root=Path(root);path=root/world;stem=f'{arm}_seed{seed}'
    verify_sources(root);name=stem+'_actual'
    if (path/f'{name}.json').exists():
        done=json.loads((path/f'{name}.json').read_text())
        assert sha(path/f'{stem}.pt')==done['checkpoint_sha256']
        assert sha(path/f'{name}_predictions.npz')==done['predictions_sha256']
        if arm=='reuse':assert sha(path/f'{stem}_scratch.pt')==done['scratch_sha256']
        return
    p=torch.load(path/f'{stem}.pt',weights_only=False,map_location='cpu')
    model=Mechanisms();model.load_state_dict(p['libraries'][0]);model.eval().requires_grad_(False)
    with np.load(path/f'{stem}_codes.npz') as codes:
        _,_,targets,noisy,mu,sd=code_tasks(path,codes,seed,arm,'training')
        calibration=codes['calibration_training'].copy()
    result,predictions=evaluate(model,targets,calibration,70000+seed,noisy=noisy)
    if arm=='reuse':
        scratch,checkpoints=fit_scratch(targets,calibration,70000+seed,config_for(root))
        result['scratch']=scratch
        save_torch(path/f'{stem}_scratch.pt',checkpoints)
    np.savez_compressed(path/f'{name}_predictions.npz',**predictions)
    result.update(world=world,seed=seed,arm=arm,basis='training',checkpoint_sha256=sha(path/f'{stem}.pt'),
                  predictions_sha256=sha(path/f'{name}_predictions.npz'),
                  output_units='global source standardized',outcome_mean=mu,outcome_std=sd)
    if arm=='reuse':result['scratch_sha256']=sha(path/f'{stem}_scratch.pt')
    write_json(path/f'{name}.json',result)
    print(f'{world}/{name} complete',flush=True)


def safe_job(fn,job):
    root=Path(job[0]);failure=root/'failures'/('_'.join([fn.__name__,*(str(v) for v in job[1:])])+'.json')
    if failure.exists():
        raise RuntimeError(f'Preserved prior failure; refusing silent retry: {failure}')
    try:
        return fn(*job)
    except Exception as exc:
        failure.parent.mkdir(exist_ok=True)
        write_json(failure,dict(function=fn.__name__,arguments=[str(v) for v in job],
            exception=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),
            proposal_sha256=APPROVED,source_sha256={n:sha(HERE/n) for n in SOURCES},
            automatic_retry_permitted=False))
        raise


def pool_jobs(fn,jobs,workers):
    errors=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(safe_job,fn,job):job for job in jobs}
        for f in as_completed(futures):
            try:f.result()
            except Exception as exc:errors.append(dict(job=[str(v) for v in futures[f]],error=str(exc)))
    if errors:
        write_json(Path(jobs[0][0])/'campaign_failed.json',dict(stage=fn.__name__,errors=errors,
            all_jobs_in_stage_attempted=True,results_and_failure_records_preserved=True))
        raise RuntimeError(f'{len(errors)} jobs failed; durable records preserved; downstream full campaign stopped')


def prepare(root):
    from encoder_reuse_data import prepare_world
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    assert sha(HERE/'ENCODER_REUSE_PROPOSAL.md')==APPROVED
    sources={name:sha(HERE/name) for name in SOURCES}
    vendor=json.loads((HERE/'vendor/DSREG_UPSTREAM.json').read_text())['sha256']
    for name,expected in vendor.items():assert sha(HERE/'vendor'/'dsreg'/name)==expected
    (root/'sources').mkdir()
    for name in SOURCES:shutil.copy2(HERE/name,root/'sources'/name)
    shutil.copy2(HERE/'ENCODER_REUSE_PROPOSAL.md',root/'approved_proposal.md')
    shutil.copy2(HERE/'ENCODER_REUSE_IMPLEMENTATION_NOTES.md',root/'implementation_notes.md')
    for name in ('ENCODER_REUSE_IMPLEMENTATION_AUDIT.md','encoder_reuse_implementation_acceptance.json'):
        if (HERE/name).exists():shutil.copy2(HERE/name,root/name)
    write_json(root/'manifest.json',dict(config=asdict(Config()),seeds=[0,1,2],worlds=['world_0','world_1','world_2'],
        arms=list(ARMS),bases=list(BASES),source_sha256=sources,vendor_sha256=vendor,proposal_sha256=APPROVED,
        implementation_notes_sha256=sha(HERE/'ENCODER_REUSE_IMPLEMENTATION_NOTES.md'),
        python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
        selection='fixed final encoder; fresh readout source validation only',
        learning_inputs='whole images and task outcomes; no private arrays',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    for i in range(3):
        path=root/f'world_{i}';prepare_world(path,i)
        with public(path) as ds:rank=estimate_dimension(ds['train_a'][:8192])
        write_json(path/'dimension.json',rank)
        print(f'world_{i}: pixel-only selected dimension {rank["dimension"]}',flush=True)


def freeze_main(root):
    root=Path(root);files={}
    for world in ('world_0','world_1','world_2'):
        path=root/world
        for seed in range(3):
            for arm in (*ARMS,'warm'):
                for basis in BASES:
                    assert (path/f'{arm}_seed{seed}_{basis}_probe.json').exists()
            for arm in ('reuse','shuffled'):assert (path/f'{arm}_seed{seed}_actual.json').exists()
        for p in path.iterdir():
            if p.suffix in ('.pt','.json','.npz') and not p.name.startswith('grading_only'):
                files[str(p.relative_to(root))]=sha(p)
    write_json(root/'main_frozen.json',dict(source_sha256=json.loads((root/'manifest.json').read_text())['source_sha256'],
                files=files,private_grading_opened_by_main=False,main_models_and_predictions_complete=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=('prepare','warmup','train','encode','probe','operational','freeze','run'),required=True)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();torch.set_num_threads(1)
    if args.phase=='prepare':prepare(args.output);return
    verify_sources(args.output,True)
    worlds=['world_0','world_1','world_2']; phases=['warmup','train','encode','probe','operational','freeze'] if args.phase=='run' else [args.phase]
    for phase in phases:
        if phase=='warmup':pool_jobs(warm_job,[(args.output,w,s) for w in worlds for s in range(3)],args.workers)
        if phase=='train':pool_jobs(train_job,[(args.output,w,s,a) for w in worlds for s in range(3) for a in ARMS],args.workers)
        if phase=='encode':pool_jobs(encode_job,[(args.output,w,s,a) for w in worlds for s in range(3) for a in (*ARMS,'warm')],args.workers)
        if phase=='probe':pool_jobs(probe_job,[(args.output,w,s,a,b) for w in worlds for s in range(3) for a in (*ARMS,'warm') for b in BASES],args.workers)
        if phase=='operational':pool_jobs(operational_job,[(args.output,w,s,a) for w in worlds for s in range(3) for a in ('reuse','shuffled')],args.workers)
        if phase=='freeze':freeze_main(args.output)


if __name__=='__main__':main()
