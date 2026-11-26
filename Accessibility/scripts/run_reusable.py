"""Three-seed reuse pilot: observable fitting first, frozen-head evaluation second."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.linalg import expm
import torch
from src.common import ROOT,save,sha
from src.models import load,encode
from src.order_world import OrderWorld,stream
from src.reusable import (Signals,rng,PAIRS,fit_neural,neural_features,fixed_univariates,dictionary,compress,
    fit_shared_moments,moment_features,downstream)


def digest(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def run_condition(out, data, observations, scenario, signals, cfg, seed, device):
    out.mkdir(parents=True,exist_ok=False)
    # Marginal input normalization and all head fitting use unlabeled data only.
    mu,sd=data['fit'].mean(0),np.maximum(data['fit'].std(0),1e-6)
    u={k:(v-mu)/sd for k,v in data.items() if k!='factors'}
    xm,xs=observations['fit'].mean(0),np.maximum(observations['fit'].std(0),1e-6)
    x={k:(v-xm)/xs for k,v in observations.items()}
    methods={};details={};states={}
    head_cfg={k:cfg[k] for k in ['scalar_width','generic_width','head_width','learning_rate','batch','steps','validation_every','alignment_weight']}
    for kind in cfg.get('head_kinds',['shared','generic']):
        for objective in cfg.get('head_objectives',(['prediction','alignment','combined'] if scenario=='reusable' else ['prediction'])):
            name=kind+'_'+objective
            fit_started=time.monotonic()
            model,state=fit_neural(u['fit'],u['fit_view'],x['fit'],
                (u['validation'],u['validation_view'],x['validation']),u['reference'],head_cfg,
                stream(cfg['namespace'],name,seed),kind,objective,device)
            torch.save(dict(weights=model.cpu().state_dict(),normalization=state,config=head_cfg),out/(name+'.pt'))
            model.to(device)
            methods[name]=lambda a,m=model,s=state:neural_features(m,s,a)
            details[name]=dict(kind=kind,objective=objective,validation_history=state['history'],
                fitting_seconds=time.monotonic()-fit_started,parameters=sum(p.numel() for p in model.parameters()),
                feature_parameters=sum(p.numel() for p in model.head.parameters()))
    fit_started=time.monotonic()
    state=fit_shared_moments(u['fit'],x['fit'],seed,cfg['covariance_cutoff'])
    np.savez_compressed(out/'shared_moments.npz',**state)
    methods['shared_moments']=lambda a:moment_features(a,state,seed)
    details['shared_moments']=dict(endpoint_eigenvalues=state['eigenvalues'],feature_parameters=20,
        fitting_seconds=time.monotonic()-fit_started,scope='Learned coefficients in a FIXED four-tanh endpoint bank; not a freely learned neural function family')
    q=np.tanh(2*u['reference']);qm,qs=q.mean(0),np.maximum(q.std(0),1e-6)
    def tanh(a):
        v=(np.tanh(2*a)-qm)/qs
        return np.column_stack([v[:,i]*v[:,j] for i,j in PAIRS])
    methods['fixed_tanh10']=tanh
    banks={}
    for bank in cfg.get('fixed_banks',['tanh','spline','random','hermite']):
        fit_started=time.monotonic()
        _,_,normal=dictionary(u['reference'],bank,seed)
        f,add,_=dictionary(u['fit'],bank,seed,normal)
        projection,info=compress(f,add,x['fit'],10,cfg['covariance_cutoff'])
        banks[bank]=normal
        name='fixed_'+bank+'_compressed10'
        methods[name]=lambda a,b=bank,n=normal,p=projection:dictionary(a,b,seed,n)[0]@p
        details[name]=dict(info,fitted_projection_parameters=projection.size,fitting_seconds=time.monotonic()-fit_started);states[name+'_projection']=projection
        states[bank+'_mean'],states[bank+'_scale']=normal
    if cfg.get('full_dictionary',True):
        methods['full_dictionary']=lambda a:np.concatenate([dictionary(a,b,seed,n)[0] for b,n in banks.items()],1)
    methods['raw_pairs10']=lambda a:np.column_stack([a[:,i]*a[:,j] for i,j in PAIRS])
    if cfg.get('fixed_candidates'):
        for bank in cfg['fixed_banks']:
            reference=fixed_univariates(u['reference'],bank,seed)
            mean,scale=reference.mean(0),np.maximum(reference.std(0),1e-6)
            for component in range(reference.shape[2]):
                def fixed(a,b=bank,c=component,m=mean,s=scale):
                    q=((fixed_univariates(a,b,seed)-m)/s)[:,:,c]
                    return np.column_stack([q[:,i]*q[:,j] for i,j in PAIRS])
                name=f'fixed_{bank}_component{component}'
                methods[name]=fixed
                details[name]=dict(feature_parameters=0,fitting_seconds=0.)
    states.update(input_mean=mu,input_scale=sd,observation_mean=xm,observation_scale=xs,tanh_mean=qm,tanh_scale=qs)
    # A common linear observation decoder makes reconstruction comparable even
    # for alignment-only heads; these decoders never change exposed features.
    def additive(a):
        return np.column_stack((np.ones(len(a)),a,(a*a-1)/np.sqrt(2),(a**3-3*a)/np.sqrt(6),np.tanh(a),np.tanh(2*a)))
    for name,feature in methods.items():
        f=feature(u['fit']);a=np.column_stack((additive(u['fit']),f))
        coef=np.linalg.lstsq(a,x['fit'],rcond=cfg['covariance_cutoff'])[0]
        v=np.column_stack((additive(u['validation']),feature(u['validation'])))
        rec=float(np.mean((v@coef-x['validation'])**2))
        details.setdefault(name,{}).update(width=f.shape[1],observation_validation_mse=rec)
        states[name+'_observation_decoder']=coef
    if cfg.get('fixed_candidates'):
        candidates=cfg['fixed_candidates']
        chosen=min(candidates,key=lambda name:(details[name]['observation_validation_mse'],name))
        methods['fixed_selected10']=methods[chosen]
        details['fixed_selected10']=dict(details[chosen],selected=chosen,
            selection='Lowest unlabeled observation-validation MSE; frozen before downstream targets.',
            selection_fit_seconds=sum(details[name].get('fitting_seconds',0.) for name in candidates))
    np.savez_compressed(out/'fixed_states.npz',**states)
    save(out/'frozen.json',dict(methods=details,input_hashes={k:digest(v) for k,v in u.items()},
        observation_hashes={k:digest(v) for k,v in observations.items()},
        state_hashes={f.name:sha(f) for f in out.glob('*') if f.suffix in ('.pt','.npz')},
        targets_used=False,graph_supplied=False))
    # Evaluator-only factors and all pair targets become available after freezing.
    factors=data['factors'];spec=cfg['scenarios'][scenario]
    y={k:signals.targets(factors[k],spec) for k in ['label_train','label_validation','test']}
    noise=[]
    for rep in range(cfg['noise_repetitions']):
        r=rng(seed,f'downstream_noise_{rep}')
        noise.append([r.normal(scale=np.sqrt(cfg['label_noise_variance']),size=y['label_train'].shape) for _ in range(2)])
    results={};normalizations={};failures={}
    for name,feature in methods.items():
        try:
            results[name],normalizations[name]=downstream(feature,u,y,cfg,noise)
        except ValueError as error:
            if str(error)!='No supported covariance directions':raise
            failures[name]='Collapsed exposed features; no reader fitted'
    np.savez_compressed(out/'readouts.npz',**results)
    np.savez_compressed(out/'readout_geometry.npz',**{name+'_'+k:v for name,d in normalizations.items() for k,v in d.items()})
    # Function alignment is diagnostic only; no permutation is sent back to fitting.
    z=factors['reference'];corr=np.corrcoef(u['reference'].T,z.T)[:5,5:]
    save(out/'complete.json',dict(methods=details,failures=failures,observed=signals.observed,
        unseen=~signals.observed,scenario=spec,config=cfg,seed=seed,
        results_sha256=sha(out/'readouts.npz'),frozen_sha256=sha(out/'frozen.json'),
        reference_factor_correlations=corr,signal_variance=float(np.mean(np.var(observations['fit'],axis=0))),
        interaction_variance=float(np.mean(np.var(signals.observe(factors['fit'],dict(spec,noise=0),np.zeros_like(observations['fit']))-
            signals.observe(factors['fit'],dict(spec,strength=0,noise=0),np.zeros_like(observations['fit'])),axis=0))),
        metric_columns=['mse','coefficient_norm','ridge','constraint_multiplier'],
        target_hashes={k:digest(v) for k,v in y.items()},noise_hashes=[digest(np.stack(v)) for v in noise]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--stage',choices=['oracle','learned'],required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/reusable_interactions.json')
    a=p.parse_args();cfg=json.loads(a.config.read_text());seed=a.seed
    if not torch.cuda.is_available():raise RuntimeError('Use the Slurm GPU allocation')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=a.output/a.stage/f'seed_{seed:02d}';out.mkdir(parents=True,exist_ok=False)
    base=Path(cfg['base_root'])/f'seed_{seed:02d}'
    manifest=json.loads((base/'base_complete.json').read_text())
    assert sha(base/'encoder.pt')==manifest['checkpoint_sha256']
    assert sha(base/'recovery.npz')==manifest['recovery_sha256']
    world=OrderWorld(manifest['config']['world'],cfg['namespace'],seed)
    counts=dict(fit=cfg['fit_n'],validation=cfg['validation_n'],reference=cfg['reference_n'],
        label_train=cfg['approximation_n'],label_validation=cfg['approximation_n'],test=cfg['test_n'])
    factors={k:rng(seed,'data_'+k).normal(size=(n,5)) for k,n in counts.items()}
    for k in ['fit','validation']:
        factors[k+'_view']=factors[k]*world.rho+np.sqrt(1-world.rho**2)*rng(seed,k+'_view').normal(size=factors[k].shape)
    signals=Signals(seed)
    if a.stage=='oracle':
        bases=dict(oracle={k:v.copy() for k,v in factors.items()})
    else:
        model,_=load(base/'encoder.pt');state=np.load(base/'recovery.npz')
        raw={k:(encode(model,world.observe(z))-state['mean'])@state['whitening'] for k,z in factors.items()}
        recovered={k:v@state['recovered'] for k,v in raw.items()}
        skew=rng(seed,'perturbation').normal(size=(5,5));skew=skew-skew.T;skew/=np.linalg.norm(skew,2)
        rotation=expm(cfg['perturbation_angle']*skew)
        bases=dict(recovered=recovered,raw=raw,perturbed={k:v@rotation for k,v in recovered.items()})
    save(out/'manifest.json',dict(config=cfg,stage=a.stage,seed=seed,base_checkpoint_sha256=manifest['checkpoint_sha256'],
         recovery_sha256=manifest['recovery_sha256'],data_hashes={k:digest(v) for k,v in factors.items()},
         original_observations_scope='Auxiliary observation channels; historical encoder inputs were not restricted to five pairs.'))
    started=time.monotonic()
    for condition,data in bases.items():
        data=dict(data,factors=factors)
        scenarios=cfg['scenarios'] if condition in ['oracle','recovered'] else ['reusable']
        for scenario in scenarios:
            spec=cfg['scenarios'][scenario]
            obs={k:signals.observe(factors[k],spec,rng(seed,'observation_noise_'+k).normal(size=(counts[k],16))) for k in ['fit','validation']}
            run_condition(out/condition/scenario,data,obs,scenario,signals,cfg,seed,'cuda')
    save(out/'complete.json',dict(stage=a.stage,seed=seed,seconds=time.monotonic()-started,complete=True))
    print(json.dumps(dict(stage=a.stage,seed=seed,complete=True)),flush=True)


if __name__=='__main__':main()
