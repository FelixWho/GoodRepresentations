"""Shared, split-safe training and diagnostics for the bounded research campaign."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtri
import torch
from .common import ROOT,save,sha
from .models import Encoder,load,encode
from .objectives import objective,sigreg,population_metrics
from .campaign_world import random,ReuseWorld
from .campaign_losses import whiten_tensor,decoder_jacobians,moment_tensor,moment_penalty,signal_spectrum
from .order_world import OrderWorld,stream
from .anchor_selection import select_anchor
from .moments import recover
from .observation_methods import fit_observation,transform_observation,fastica


class HistoricalWorld:
    def __init__(self,cfg,seed):
        self.base=Path(cfg['old_root'])/f'seed_{seed:02d}'
        manifest=json.loads((self.base/'base_complete.json').read_text())
        for file,key in [('encoder.pt','checkpoint_sha256'),('recovery.npz','recovery_sha256')]:
            if sha(self.base/file)!=manifest[key]:raise ValueError('Historical checkpoint hash mismatch')
        self.world=OrderWorld(manifest['config']['world'],cfg['namespace'],seed)
        self.seed=seed
    def sample(self,n,name):
        x,z,_=self.world.evaluation_pairs(n,name)
        return x,z


def head_config(full=False,quick=False):
    c=json.loads((ROOT/'configs/reusable_interactions.json').read_text())
    c.update(namespace='reuse_campaign_v1',head_kinds=['shared','pair','generic'] if full else ['shared'],
             head_objectives=['prediction'],fixed_banks=['tanh','spline','hermite','random'] if full else ['tanh'],
             full_dictionary=full,scenarios={'reusable':dict(strength=1.,noise=.05)})
    if quick:c.update(fit_n=128,validation_n=64,reference_n=640,test_n=64,approximation_n=128,
        budgets=[32,128],noise_repetitions=1,steps=2,batch=32,validation_every=1)
    return c


def bundle(world,hcfg,prefix='head',pair_spec=None):
    sizes=dict(fit=hcfg['fit_n'],validation=hcfg['validation_n'],reference=hcfg['reference_n'],
        label_train=hcfg['approximation_n'],label_validation=hcfg['approximation_n'],test=hcfg['test_n'])
    x,z={},{}
    for k,n in sizes.items():
        a,b=world.sample(n,prefix+'_'+k,**(pair_spec or {}))
        x[k],z[k]=a[0],b[0]
        if k in ['fit','validation']:x[k+'_view'],z[k+'_view']=a[1],b[1]
    return x,z


def fit_encoder(out,world,cfg,seed,device,method='logdet',lam=.1,joint=None,initial=None,pair_spec=None,
                signal_columns='last',signal_floor=None):
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    samples,_=world.sample(cfg['encoder_pool'],'encoder_pool',**(pair_spec or {}))
    validation,_=world.sample(cfg['recovery_calibration'],'encoder_validation',**(pair_spec or {}))
    flat=samples.reshape(-1,samples.shape[-1]);s=stream(cfg['namespace'],'encoder',seed)%(2**63-1)
    if initial is None:
        constructor=dict(inputs=flat.shape[1],d=5,architecture='mlp',width=cfg['encoder_width'],
            mean=flat.mean(0),std=np.maximum(flat.std(0),1e-6),seed=s)
        model=Encoder(**constructor)
    else:model,p=load(initial);constructor=p['constructor']
    model.to(device);torch.manual_seed(s)
    predictor=torch.nn.Sequential(torch.nn.Linear(5,cfg['encoder_width']),torch.nn.Tanh(),torch.nn.Linear(cfg['encoder_width'],5)).to(device) if method=='predictor' else None
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    pool=tensor(samples);val=tensor(validation)
    parameters=list(model.parameters())+(list(predictor.parameters()) if predictor else [])
    optimizer=torch.optim.AdamW(parameters,lr=cfg['encoder_lr'],weight_decay=1e-4)
    gen=torch.Generator(device=device).manual_seed(s)
    steps=cfg['joint_steps'] if initial else cfg['encoder_steps']
    floor=None;history=[]
    def signal(h,x):
        # Historical dense rendering needs its designated anchor. The new
        # additive/cycle worlds have compatible H3 tensors in every channel.
        observed=((x-model.mean)/model.std).double()
        if signal_columns=='last':observed=observed[:,-1:]
        elif signal_columns!='all':raise ValueError(signal_columns)
        return moment_tensor(whiten_tensor(h),observed)
    if joint=='higher':
        with torch.no_grad():
            floor=signal_spectrum(signal(model(val[0]),val[0]))*cfg['moment_floor_fraction'] if signal_floor is None else torch.as_tensor(signal_floor,dtype=torch.float64,device=device)
        if float(floor.min())<=1e-6:raise ValueError('Reference signal has insufficient rank; E is blocked')
        save(out/'signal_guard.json',dict(floor=floor,weight=cfg['moment_guard_weight'],
            scope='Penalty excludes total annihilation and rank loss as a global minimizer, relative to the reference spectrum; no guarantee for the sum with SSL or on population signal.'))
    for step in range(1,steps+1):
        ids=torch.randint(len(pool[0]),(cfg['encoder_batch'],),generator=gen,device=device)
        x=pool[:,ids];z=model(x)
        directions=torch.randn(5,16,generator=gen,device=device);directions/=directions.norm(dim=0)
        if predictor is None:base,task,reg=objective(z,method,directions,lam)
        else:
            # Symmetric predictor, stopped targets; both views also receive SIGReg.
            task=((predictor(z[0])-z[1].detach()).square().mean()+(predictor(z[1])-z[0].detach()).square().mean())/8
            reg=sigreg(z,directions);base=(1-lam)*task+lam*reg
        penalty=base.new_zeros(());diag={}
        if joint=='dsreg':
            penalty=decoder_jacobians(whiten_tensor(z[0]),((x[0]-model.mean)/model.std).double()).abs().mean()
        elif joint=='higher':penalty,diag=moment_penalty(signal(z[0],x[0]),floor,cfg['moment_guard_weight'])
        loss=base+cfg['joint_weight']*penalty
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite encoder objective')
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step%500==0 or step==steps:
            record=dict(step=step,ssl=float(base.detach()),task=float(task.detach()),sigreg=float(reg.detach()),joint=float(penalty.detach()))
            if floor is not None:
                with torch.no_grad():_,a=moment_penalty(signal(model(val[0]),val[0]),floor,cfg['moment_guard_weight'])
                record['validation_signal']={k:v.detach().cpu().numpy() for k,v in a.items()}
            history.append(record);print(out.name,record['step'],record['ssl'],flush=True)
    torch.save(dict(constructor=constructor,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
        predictor=None if predictor is None else {k:v.detach().cpu() for k,v in predictor.state_dict().items()}),out/'encoder.pt')
    model.eval()
    raw=np.stack([encode(model,a) for a in validation])
    metrics=population_metrics(raw,slices=32)
    if predictor is not None:
        with torch.no_grad():metrics['learned_predictor_mse']=float(((predictor(tensor(raw[0]))-tensor(raw[1])).square().mean()+(predictor(tensor(raw[1]))-tensor(raw[0])).square().mean())/2)
    test_signal=None
    if floor is not None:
        test_x=world.sample(cfg['recovery_calibration'],'signal_test',**(pair_spec or {}))[0][0]
        with torch.no_grad():_,test_signal=moment_penalty(signal(model(tensor(test_x)),tensor(test_x)),floor,cfg['moment_guard_weight'])
        test_signal={k:v.detach().cpu().numpy() for k,v in test_signal.items()}
    # Matching uses unlabeled validation only; whitened CF isolates higher moments.
    mu,w,_=normalize(raw[0]);white=population_metrics((raw-mu)@w,slices=32)
    save(out/'training.json',dict(config=cfg,objective=method,sigreg_weight=lam,joint=joint,history=history,
        initial_sha256=sha(initial) if initial else None,steps=steps,seconds=time.monotonic()-started,
        encoder_parameters=sum(p.numel() for p in model.parameters()),predictor_parameters=0 if predictor is None else sum(p.numel() for p in predictor.parameters()),
        checkpoint_sha256=sha(out/'encoder.pt'),validation=metrics,validation_whitened=white,
        targets_used=False,selection='fixed final update',test_signal=test_signal,test_signal_guard_pass=None if floor is None else bool(np.min(test_signal['spectrum']/floor.cpu().numpy())>=1),signal_guard_pass=None if floor is None else bool(np.min(history[-1]['validation_signal']['spectrum']/floor.cpu().numpy())>=1)))
    return model


def normalize(x):
    mean=x.mean(0);cov=np.cov(x,rowvar=False,bias=True);eig=np.linalg.eigvalsh(cov)
    # Same orientation as the joint whitening loss; independent calibration split.
    w=np.linalg.solve(np.linalg.cholesky(cov+1e-4*np.eye(x.shape[1])),np.eye(x.shape[1])).T
    return mean,w,eig


def recover_codes(out,encode_fn,world,cfg,seed,pair_spec=None,designated=False):
    out.mkdir(parents=True,exist_ok=True)
    sizes=[cfg['recovery_calibration'],cfg['recovery_fit'],cfg['recovery_selection'],cfg['recovery_selection']]
    x=[world.sample(n,'recovery_'+k,**(pair_spec or {}))[0][0] for n,k in zip(sizes,['normalization','fit','selection','diagnostic'])]
    return recover_arrays(out,[encode_fn(a) for a in x],x,cfg,seed,designated)


def recover_arrays(out,codes,x,cfg,seed,designated=False):
    out.mkdir(parents=True,exist_ok=True)
    mean,white,eig=normalize(codes[0]);u=[(a-mean)@white for a in codes[1:]]
    xm,xs=x[1].mean(0),np.maximum(x[1].std(0),1e-6);xx=[(a-xm)/xs for a in x[1:]]
    if designated:
        rotations,info=recover(*[v for a,b in zip(u,xx) for v in (a,b[:,-1])],seed)
        higher=rotations['residual_joint']
    else:higher,info,_=select_anchor(*[v for a,b in zip(u,xx) for v in (a,b)],seed,candidates=8)
    sys.path.insert(0,str(ROOT.parent/'CompositionalMVP'))
    from image_dsreg_adapter import fit_from_images
    ds=fit_from_images(u[0],xx[0],seed,n_anchors=min(128,len(u[0])),k=min(128,len(u[0])-1),
        steps=cfg['dsreg_steps'],restarts=cfg['dsreg_restarts'],whiten_input=False)
    np.savez_compressed(out/'maps.npz',mean=mean,whitening=white,higher=higher,dsreg=ds.weight.numpy(),dsreg_bias=ds.bias.numpy())
    save(out/'recovery.json',dict(higher=info,dsreg=ds.info,covariance_eigenvalues=eig,designated_anchor=designated,
        splits=['recovery_normalization','recovery_fit','recovery_selection','recovery_diagnostic'],latent_labels_used=False))
    def transform(a,kind='raw'):
        q=(a-mean)@white
        return q@higher if kind=='higher' else q@ds.weight.numpy()+ds.bias.numpy() if kind=='dsreg' else q
    return transform


def diagnostics(out,data,factors,observations,seed):
    """Evaluation only, after every map/head has been frozen."""
    fit,test=data['label_train'],data['test'];z,zt=factors['label_train'],factors['test']
    mean=fit.mean(0);std=np.maximum(fit.std(0),1e-8);a=(fit-mean)/std;b=(test-mean)/std
    corr=np.corrcoef(a.T,z.T)[:5,5:];i,j=linear_sum_assignment(-abs(corr))
    aligned=np.empty_like(b);aligned[:,j]=b[:,i]*np.sign(corr[i,j])
    def linear(x,v,y,target):
        x=np.column_stack((np.ones(len(x)),x));v=np.column_stack((np.ones(len(v)),v))
        return float(np.mean((v@np.linalg.lstsq(x,y,rcond=1e-8)[0]-target)**2))
    r=random(seed,'information_diagnostic');weight=r.normal(size=(5,256))/np.sqrt(5);bias=r.normal(size=256)
    nonlinear=lambda v:np.column_stack((v,np.tanh(v@weight+bias)))
    from .reusable import PAIRS
    pairs=lambda v:np.column_stack([v[:,i]*v[:,j] for i,j in PAIRS])
    view_mean=data['fit'].mean(0);view_scale=np.maximum(data['fit'].std(0),1e-8)
    views={k:(data[k]-view_mean)/view_scale for k in ['fit','fit_view','validation','validation_view']}
    nonlinear_view_mse=linear(nonlinear(views['fit']),nonlinear(views['validation']),views['fit_view'],views['validation_view'])
    t=moment_tensor(torch.as_tensor(data['fit']),torch.as_tensor(observations['fit']))
    spectrum=signal_spectrum(t).numpy();total=float(t.square().sum());diag=sum(float(t[:,k,k,k].square().sum()) for k in range(5))
    save(out/'representation_diagnostics.json',dict(axis_mse=float(np.mean((aligned-zt)**2)),linear_factor_mse=linear(a,b,z,zt),
        nonlinear_factor_probe_mse=linear(nonlinear(a),nonlinear(b),z,zt),pair_product_mse=linear(pairs(a),pairs(b),pairs(z),pairs(zt)),
        raw_linear_pair_product_mse=linear(a,b,pairs(z),pairs(zt)),nonlinear_view_prediction_mse=nonlinear_view_mse,
        signal_spectrum=spectrum,total_moment_energy=total,off_diagonal_moment_energy=total-diag,
        population=population_metrics(np.stack((data['fit'],data['fit_view'])),slices=32),
        information_probe_scope='Fixed tanh256 nonlinear probe is an accessibility diagnostic, not a mutual-information estimate or proof of retained information.'))


def observation_baselines(out,x,seed):
    out.mkdir(parents=True,exist_ok=True);methods={}
    for name in ['pca_all','kernel_1']:
        state,info=fit_observation(x,5,name,seed)
        np.savez_compressed(out/(name+'.npz'),**state);save(out/(name+'.json'),info)
        methods[name]=lambda a,s=state,n=name:transform_observation(a,s,n)
    methods['ica_all']=fit_ica(out,x,seed)
    return methods


def fit_ica(out,x,seed,gaussianize=True):
    """ICA on every observation coordinate, optionally mapped to Gaussian marginals."""
    out.mkdir(parents=True,exist_ok=True)
    m,w,info=fastica(x,random(seed,'ica_all'),steps=500)
    values=(x-m)@w
    nodes,weights=np.polynomial.hermite.hermgauss(64)
    logcosh=lambda v:np.logaddexp(v,-v)-np.log(2)
    contrast=(logcosh(values).mean(0)-weights@logcosh(np.sqrt(2)*nodes)/np.sqrt(np.pi))**2
    selected=np.argsort(contrast)[-5:];w=w[:,selected];reference=np.sort((x-m)@w,axis=0)
    probabilities=(np.arange(len(reference))+.5)/len(reference)
    def ica(a):
        v=(a-m)@w
        return np.column_stack([ndtri(np.interp(v[:,j],reference[:,j],probabilities)) for j in range(5)])
    np.savez_compressed(out/'ica_all.npz',mean=m,weight=w,reference=reference)
    save(out/'ica_all.json',dict(info,selected=selected,contrast=contrast,selection='largest unlabeled marginal logcosh contrast; five dimensions supplied'))
    return ica if gaussianize else lambda a:(a-m)@w
