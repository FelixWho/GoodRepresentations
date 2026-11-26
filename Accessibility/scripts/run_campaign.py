"""Three-seed campaign workers; no confirmatory expansion is submitted here."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT,save,sha
from src.models import load,encode
from src.campaign_world import ReuseWorld,random,distort
from src.campaign import (HistoricalWorld,head_config,bundle,fit_encoder,recover_codes,recover_arrays,
    diagnostics,observation_baselines)
from src.reusable import Signals
from run_reusable import run_condition


def evaluate(out,data,z,observations,world,hcfg,seed,device,metadata=None):
    run_condition(out,dict(data,factors=z),observations,'reusable',world,hcfg,seed,device)
    diagnostics(out,data,z,observations,seed)
    save(out/'case.json',metadata or {})


def guarded(out,name,fn,failures):
    try:return fn()
    except Exception as error:
        failures.append(dict(case=name,type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        save(out/'failures.json',failures);print(traceback.format_exc(),flush=True)
        return None


def joint(out,cfg,seed,device,quick,failures):
    world=HistoricalWorld(cfg,seed);hcfg=head_config(quick=quick);signals=Signals(seed)
    hcfg['scenarios']['reusable']['noise']=.1
    x,z=bundle(world,hcfg);obs={k:signals.observe(z[k],dict(strength=1.,noise=.1),random(seed,'aux_'+k).normal(size=(len(z[k]),16))) for k in ['fit','validation']}
    for method,penalty in [('A',None),('D','dsreg'),('E','higher')]:
        def run():
            model=fit_encoder(out/method,world,cfg,seed,device,joint=penalty,initial=world.base/'encoder.pt')
            transform=recover_codes(out/method/'recovery',lambda a:encode(model,a),world,cfg,seed,designated=True)
            methods=[('A','raw'),('B','dsreg'),('C','higher')] if method=='A' else [(method,'raw'),(method+'_aligned','dsreg' if method=='D' else 'higher')]
            codes={k:encode(model,a) for k,a in x.items()}
            for label,kind in methods:
                guarded(out,label,lambda l=label,k=kind:evaluate(out/'evaluations'/l,{key:transform(a,k) for key,a in codes.items()},z,obs,signals,hcfg,seed,device,
                    dict(method=l,encoder=method,postprocessing=k,joint_finetuning=True)),failures)
        guarded(out,method,run,failures)


def new_world(cfg,seed,unrelated=False,**kw):
    return ReuseWorld(seed,cfg['world_families'][seed%len(cfg['world_families'])],unrelated,
        noise=cfg['world_noise'],strength=cfg['world_strength'],**kw)


def oracle(out,cfg,seed,device,quick,failures):
    for unrelated in [False,True]:
        name='unrelated' if unrelated else 'reusable';world=new_world(cfg,seed,unrelated)
        hc=head_config(full=True,quick=quick);hc['scenarios']['reusable']['unrelated']=unrelated
        x,z=bundle(world,hc)
        guarded(out,name,lambda:evaluate(out/name,z,z,{k:x[k] for k in ['fit','validation']},world,hc,seed,device,
            dict(world=world.metadata(),oracle=True)),failures)
    # Feasibility gate is implementation completion, not downstream performance
    # selection. Poor oracle results remain visible and prohibit later expansion.


def reuse(out,cfg,seed,device,quick,failures):
    for unrelated in [False,True]:
        name='unrelated' if unrelated else 'reusable';world=new_world(cfg,seed,unrelated)
        hc=head_config(full=True,quick=quick);hc['scenarios']['reusable']['unrelated']=unrelated
        def run():
            base=out/name;model=fit_encoder(base/'jepa',world,cfg,seed,device)
            transform=recover_codes(base/'recovery',lambda a:encode(model,a),world,cfg,seed)
            x,z=bundle(world,hc);obs={k:x[k] for k in ['fit','validation']}
            codes={k:encode(model,a) for k,a in x.items()}
            for kind in ['raw','dsreg','higher']:
                guarded(out,name+'/'+kind,lambda k=kind:evaluate(base/k,{key:transform(a,k) for key,a in codes.items()},z,obs,world,hc,seed,device,
                    dict(world=world.metadata(),representation=k,original_observations=True)),failures)
            normalization,_=world.sample(cfg['recovery_fit'],'observation_fit')
            baselines=observation_baselines(base/'observation_baselines',normalization[0],seed)
            for label,fn in baselines.items():
                def fit_baseline(l=label,f=fn):
                    t=recover_codes(base/'observation_baselines'/l,f,world,cfg,seed)
                    # Include both plain preprocessing and the same recovery algorithm.
                    for kind in ['raw','higher']:
                        guarded(out,name+'/'+l+'/'+kind,lambda k=kind:evaluate(base/(l+'_'+k),{key:t(f(a),k) for key,a in x.items()},z,obs,world,hc,seed,device,
                            dict(world=world.metadata(),representation=l,postprocessing=k,original_observations=True)),failures)
                guarded(out,name+'/'+label,fit_baseline,failures)
        guarded(out,name,run,failures)


def distortion(out,cfg,seed,device,quick,failures):
    # Keep the previous pilot's true functions/auxiliary observations so the
    # historical raw and recovered errors have the same downstream mechanism.
    signals=Signals(seed);hc=head_config(quick=quick);hc['scenarios']['reusable']['noise']=.1
    world=HistoricalWorld(cfg,seed);x,z=bundle(world,hc)
    obs={k:signals.observe(z[k],dict(strength=1.,noise=.1),random(seed,'aux_'+k).normal(size=(len(z[k]),16))) for k in ['fit','validation']}
    sizes=[cfg['recovery_calibration'],cfg['recovery_fit'],cfg['recovery_selection'],cfg['recovery_selection']]
    calibration=[world.sample(n,'distortion_recovery_'+str(i))[1][0] for i,n in enumerate(sizes)]
    cal_obs=[signals.observe(a,dict(strength=1.,noise=.1),random(seed,'cal_obs_'+str(i)).normal(size=(len(a),16))) for i,a in enumerate(calibration)]
    cases=[('identity',0.)]+[(k,s) for k in ['rotation','nonlinear_mixing','coordinatewise','noise'] for s in cfg['distortion_strengths']]
    for kind,strength in cases:
        label=f'{kind}_{strength:g}'
        def run():
            data={k:distort(v,kind,strength,seed,k) for k,v in z.items()}
            codes=[distort(a,kind,strength,seed,'cal_'+str(i)) for i,a in enumerate(calibration)]
            transform=recover_arrays(out/label/'recovery',codes,cal_obs,cfg,seed)
            for method in ['raw','dsreg','higher']:
                guarded(out,label+'/'+method,lambda m=method:evaluate(out/label/m,{k:transform(a,m) for k,a in data.items()},z,obs,signals,hc,seed,device,
                    dict(distortion=kind,strength=strength,recovery=m,information_lost=kind=='noise',gaussian_noise_factor_bayes_mse=strength**2/(1+strength**2) if kind=='noise' else 0.)),failures)
            if kind in ['nonlinear_mixing','coordinatewise','noise'] and strength==max(cfg['distortion_strengths']):
                expanded=copy.deepcopy(hc);expanded['scalar_width']=64
                guarded(out,label+'/capacity64',lambda:evaluate(out/label/'capacity64',{k:transform(a) for k,a in data.items()},z,obs,signals,expanded,seed,device,
                    dict(distortion=kind,strength=strength,recovery='raw',scalar_width=64)),failures)
                for gain in [.5,2.]:
                    scalar=Signals(seed);scalar.slopes*=gain
                    q,w=np.polynomial.hermite.hermgauss(128)
                    values=(np.tanh(np.sqrt(2)*q[:,None,None]*scalar.slopes)*scalar.weights).sum(-1)
                    scalar.scale=np.sqrt(w@(values*values)/np.sqrt(np.pi))
                    ox={k:scalar.observe(z[k],dict(strength=1.,noise=.1),random(seed,'aux_'+k).normal(size=(len(z[k]),16))) for k in ['fit','validation']}
                    derivative=(scalar.slopes[None]*(1-np.tanh(np.sqrt(2)*q[:,None,None]*scalar.slopes)**2)*scalar.weights[None]).sum(-1)/scalar.scale
                    guarded(out,label+'/gain'+str(gain),lambda s=scalar,o=ox,g=gain,d=derivative:evaluate(out/label/('gain'+str(g)),{k:transform(a) for k,a in data.items()},z,o,s,hc,seed,device,
                        dict(distortion=kind,strength=strength,recovery='raw',gain=g,scalar_derivative_energy=w@(d*d)/np.sqrt(np.pi))),failures)
        guarded(out,label,run,failures)
    model,_=load(world.base/'encoder.pt');state=np.load(world.base/'recovery.npz')
    for method in ['actual_raw','actual_recovered']:
        data={k:(encode(model,v)-state['mean'])@state['whitening'] for k,v in x.items()}
        if method=='actual_recovered':data={k:a@state['recovered'] for k,a in data.items()}
        guarded(out,method,lambda:evaluate(out/method,data,z,obs,signals,hc,seed,device,dict(distortion=method,reused_checkpoint=sha(world.base/'encoder.pt'))),failures)


def objectives(out,cfg,seed,device,quick,failures):
    hc=head_config(quick=quick)
    for name,spec in cfg['objective_conditions'].items():
        def run():
            world=new_world(cfg,seed);world.strength=spec['strength']
            pair={k:spec[k] for k in ['rho','sign_flip'] if k in spec};base=out/name
            records={};models={}
            for method in ['alignment','predictor','logdet']:
                for lam in cfg['sigreg_weights']:
                    label=method+'_'+str(lam)
                    m=fit_encoder(base/label,world,cfg,seed,device,method=method,lam=lam,pair_spec=pair)
                    records[label]=json.loads((base/label/'training.json').read_text());models[label]=m.cpu()
            # Joint validation matching over predeclared regularization candidates.
            # Never choose by latent or downstream performance.
            import itertools
            def marginal(label):
                a=records[label];v=a['validation']['views'];w=a['validation_whitened']['views']
                return np.array([np.mean([i['covariance_rmse'] for i in v]),np.mean([i['gaussian_cf_unbiased'] for i in w])])
            triples=list(itertools.product(*[[m+'_'+str(l) for l in cfg['sigreg_weights']] for m in ['alignment','predictor','logdet']]))
            tolerance=np.array([.1,.002]);score=lambda t:float(np.max(np.ptp(np.stack([marginal(l) for l in t]),axis=0)/tolerance))
            selected=min(triples,key=lambda t:(score(t),sum(marginal(l)[0] for l in t)))
            matched=score(selected)<=1 and all(all(v['rank']==5 for v in records[l]['validation']['views']) for l in selected)
            save(base/'matching.json',dict(selected=selected,matched=matched,normalized_gap=score(selected),tolerance=tolerance,
                candidates={l:marginal(l) for l in records},targets_used=False,rule='minimize worst pairwise covariance/whitened-CF gap; tie-break covariance error'))
            x,z=bundle(world,hc,pair_spec=pair);obs={k:x[k] for k in ['fit','validation']}
            local=copy.deepcopy(hc);local['scenarios']['reusable']['strength']=world.strength
            for label in selected:
                model=models[label].to(device);method=label.rsplit('_',1)[0]
                transform=recover_codes(base/label/'recovery',lambda a:encode(model,a),world,cfg,seed,pair_spec=pair)
                codes={k:encode(model,a) for k,a in x.items()}
                for recovery in ['raw','higher']:
                    guarded(out,name+'/'+label+'/'+recovery,lambda r=recovery:evaluate(base/'evaluations'/(method+'_'+r),{k:transform(a,r) for k,a in codes.items()},z,obs,world,local,seed,device,
                        dict(objective=method,condition=spec,selected=label,marginals_matched=matched,recovery=r)),failures)
                model.cpu()
        guarded(out,name,run,failures)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--stage',choices=['oracle','joint','distortion','reuse','objectives'],required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/next_campaign.json');p.add_argument('--quick',action='store_true');p.add_argument('--cpu',action='store_true')
    a=p.parse_args();cfg=json.loads(a.config.read_text());device='cpu' if a.cpu else 'cuda'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Use a Slurm GPU allocation')
    if a.quick:cfg.update(encoder_steps=2,joint_steps=2,encoder_pool=128,encoder_batch=64,recovery_fit=256,recovery_calibration=256,recovery_selection=256,dsreg_steps=2,dsreg_restarts=1,distortion_strengths=[1.],objective_conditions={'reference':cfg['objective_conditions']['reference']})
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=a.output/a.stage/f'seed_{a.seed:02d}';out.mkdir(parents=True,exist_ok=False)
    save(out/'manifest.json',dict(stage=a.stage,seed=a.seed,config=cfg,slurm_job=os.getenv('SLURM_JOB_ID'),quick=a.quick))
    failures=[];started=time.monotonic()
    globals()[dict(joint='joint',distortion='distortion',oracle='oracle',reuse='reuse',objectives='objectives')[a.stage]](out,cfg,a.seed,device,a.quick,failures)
    save(out/'complete.json',dict(complete=not failures,failures=failures,seconds=time.monotonic()-started))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
