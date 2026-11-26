"""Unlabeled calibration and diagnostics for the regularization-strength sweep."""
from pathlib import Path
import numpy as np
import torch
from .common import ROOT,read_json
from .models import Encoder,load,encode
from .campaign import HistoricalWorld,normalize
from .campaign_world import ReuseWorld,random
from .campaign_losses import whiten_tensor,decoder_jacobians,moment_tensor,moment_penalty,signal_spectrum
from .objectives import objective,population_metrics
from .order_world import stream
from .baselines import dependency_matrix
from .moments import phi2


class ControlWorld(ReuseWorld):
    """Identifiable monotone cubics with private or dense observation footprints."""
    def __init__(self,seed,layout):
        super().__init__(seed);self.layout=layout;self.mixing=dependency_matrix(5,layout)
    def observe(self,z,scenario=None,noise=None):
        h=(z+self.cubic*z**3)/np.sqrt(1+6*self.cubic+15*self.cubic**2)
        x=h@self.mixing.T
        return x if noise is None else x+self.noise*noise
    def sample(self,n,name):
        r=random(self.seed,'weight_controls_'+name);z=r.normal(size=(n,5))
        x=np.stack([self.observe(z,noise=r.normal(size=(n,10))) for _ in range(2)])
        return x,np.stack((z,z))


def settings(path=None):
    sweep=read_json(Path(path or ROOT/'configs/weight_sweep.json'))
    cfg=read_json(ROOT/'configs'/sweep['base_config'])
    return sweep,cfg


def world_for(name,cfg,seed):
    if name=='historical':return HistoricalWorld(cfg,seed)
    if name=='original':return ReuseWorld(seed,cfg['world_families'][seed%len(cfg['world_families'])],noise=cfg['world_noise'],strength=cfg['world_strength'])
    return ControlWorld(seed,name.split('_')[0])


def initial_model(world,cfg,seed):
    if isinstance(world,HistoricalWorld):return load(world.base/'encoder.pt')
    x=world.sample(cfg['encoder_pool'],'encoder_pool')[0];flat=x.reshape(-1,x.shape[-1])
    constructor=dict(inputs=flat.shape[1],d=5,architecture='mlp',width=cfg['encoder_width'],mean=flat.mean(0),std=np.maximum(flat.std(0),1e-6),seed=stream(cfg['namespace'],'encoder',seed)%(2**63-1))
    return Encoder(**constructor),dict(constructor=constructor)


def bank(x,model,name):
    v=((x-model.mean)/model.std).double()
    return v[:,-1:] if name=='historical' else v


def tensor_signal(model,x,name):
    return moment_tensor(whiten_tensor(model(x)),bank(x,model,name))


def gradient_ratios(model,world,name,floor,cfg,sweep,seed,device):
    """Both penalties at the identical checkpoint/batches; no factor labels."""
    model=model.to(device);parameters=list(model.parameters())
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    pool=tensor(world.sample(cfg['encoder_pool'],'encoder_pool')[0])
    generator=torch.Generator(device=device).manual_seed(stream(cfg['namespace'],'encoder',seed)%(2**63-1))
    floor=torch.as_tensor(floor,dtype=torch.float64,device=device);rows=[]
    for _ in range(sweep['gradient_batches']):
        ids=torch.randint(len(pool[0]),(cfg['encoder_batch'],),generator=generator,device=device);x=pool[:,ids];z=model(x)
        directions=torch.randn(5,16,generator=generator,device=device);directions/=directions.norm(dim=0)
        base,_,_=objective(z,'logdet',directions,.1)
        u=whiten_tensor(z[0]);xd=((x[0]-model.mean)/model.std).double()
        losses={'D':decoder_jacobians(u,xd).abs().mean(),
                'E':moment_penalty(moment_tensor(u,bank(x[0],model,name)),floor,cfg['moment_guard_weight'])[0]}
        flatten=lambda loss:torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss,parameters,retain_graph=True)])
        g0=flatten(base);norm=float(g0.norm());row=dict(jepa_norm=norm,jepa_loss=float(base.detach()))
        for method,loss in losses.items():
            g=flatten(loss);n=float(g.norm())
            row[method]=dict(norm=n,ratio=n/max(norm,1e-30),cosine=float(g@g0)/(n*norm+1e-30),loss=float(loss.detach()))
        rows.append(row)
    return dict(batches=rows,median_ratio={m:float(np.median([r[m]['ratio'] for r in rows])) for m in ['D','E']},checkpoint='common starting encoder',latent_labels_used=False)


def calibrated_weights(calibrations,sweep):
    result={}
    for method in ['D','E']:
        ratio=float(np.median([c['median_ratio'][method] for c in calibrations]))
        positive=[v for v in sweep['weights'] if v>0];weights=list(positive)
        low,high=sweep['gradient_coverage']
        if not np.isfinite(ratio) or ratio<=1e-12:
            result[method]=dict(weights=weights,ratio=None,weak_gradient=True,extra_weights=[]);continue
        extra=[]
        if min(positive)*ratio>low or max(positive)*ratio<high:
            for target in sweep['relative_gradient_targets']:
                weight=float(f'{target/ratio:.8g}')
                if not any(np.isclose(weight,w,rtol=1e-5,atol=0) for w in weights):extra.append(weight)
        result[method]=dict(weights=sorted(weights+extra),ratio=ratio,extra_weights=extra,weak_gradient=False)
    return result


def case_name(method,weight):return f'{method}_lambda{weight:.8g}'


def signal_screen(u,x,seed,permutations):
    """Independent split and permutation noise diagnostics, not an exact p-value."""
    result=[];tensor=lambda a:torch.as_tensor(a,dtype=torch.float64)
    for index,ids in enumerate(np.array_split(np.arange(len(u)),2)):
        a,b=u[ids],x[ids];f=phi2(a);half=len(a)//2;r=np.empty_like(b)
        for fit,test in [(slice(half,None),slice(0,half)),(slice(0,half),slice(half,None))]:
            coef=np.linalg.solve(f[fit].T@f[fit]+1e-4*np.eye(f.shape[1]),f[fit].T@b[fit]);r[test]=b[test]-f[test]@coef
        eye=np.eye(5);h=np.einsum('ni,nj,nk->nijk',a,a,a)
        h-=np.einsum('ni,jk->nijk',a,eye)+np.einsum('nj,ik->nijk',a,eye)+np.einsum('nk,ij->nijk',a,eye)
        h=h.reshape(len(a),-1);t=(r.T@h/len(a)).reshape(b.shape[1],5,5,5)
        spectrum=signal_spectrum(tensor(t)).numpy();null=[];rng=random(seed,'signal_permutations_'+str(index))
        for _ in range(permutations):
            null_t=(r[rng.permutation(len(r))].T@h/len(r)).reshape(t.shape)
            null.append(float(signal_spectrum(tensor(null_t))[0]))
        threshold=float(np.quantile(null,.95))
        result.append(dict(spectrum=spectrum,permutation_operator_norm95=threshold,null_operator_norms=null,
            smallest_signal_above_noise=float(spectrum[-1]-threshold)))
    return dict(splits=result,noise_pass=all(r['smallest_signal_above_noise']>0 for r in result),
        reproducible_strength=min(r['smallest_signal_above_noise'] for r in result),
        scope='Conservative finite-sample screen: smallest observed singular value exceeds the95th percentile largest permutation-noise singular value in both independent splits. Not a confidence guarantee.')


def unlabeled_metrics(model,world,name,cfg,sweep,seed,floor,split):
    """Selection can read validation outputs; test outputs remain separate."""
    x=world.sample(sweep['signal_n'],'weight_'+split)[0]
    calibration=world.sample(cfg['recovery_calibration'],'weight_normalization')[0][0]
    mean,w,eig=normalize(encode(model,calibration));code=np.stack([encode(model,v) for v in x]);u=(code-mean)@w
    xm=model.mean.detach().cpu().numpy();xs=model.std.detach().cpu().numpy();obs=(x[0]-xm)/xs
    signal_obs=obs[:,-1:] if name=='historical' else obs
    t=moment_tensor(torch.tensor(u[0]),torch.tensor(signal_obs));loss,diag=moment_penalty(t,torch.tensor(floor),cfg['moment_guard_weight'])
    # DSReg validation uses a larger pool than the training batches; same
    # validation estimator and examples for every weight, never latent Jacobians.
    jac=decoder_jacobians(torch.tensor(u[0]),torch.tensor(obs),k=128,anchors=128)
    fitx=world.sample(4096,'weight_decoder_fit')[0][0];fit=(encode(model,fitx)-mean)@w
    r=random(seed,'weight_observation_probe');weight=r.normal(size=(5,256))/np.sqrt(5);bias=r.normal(size=256)
    feature=lambda v:np.column_stack((np.ones(len(v)),v,np.tanh(v@weight+bias)))
    coef=np.linalg.lstsq(feature(fit),(fitx-xm)/xs,rcond=1e-8)[0]
    reconstruction=float(np.mean((feature(u[0])@coef-obs)**2))
    screen=signal_screen(u[0],signal_obs,seed,sweep['null_permutations'])
    raw=population_metrics(code,slices=32);white=population_metrics(u,slices=32)
    point=bool(np.all(diag['spectrum'].numpy()>=floor))
    return dict(dsreg_loss=float(jac.abs().mean()),higher_loss=float(loss),signal={k:v.numpy() for k,v in diag.items()},
        point_guard_pass=point,signal_screen=screen,signal_valid=point and screen['noise_pass'],observation_reconstruction_mse=reconstruction,
        population=raw,whitened_population=white,normalization_eigenvalues=eig,latent_labels_used=False,split=split)


def eligible(metric,baseline,method,sweep):
    c=sweep['selection'];views=metric['population']['views'];reasons=[]
    if any(v['rank']!=5 or min(v['eigenvalues'])<c['min_covariance_eigenvalue'] for v in views):reasons.append('rank_or_variance')
    if max(v['covariance_rmse'] for v in views)>c['max_covariance_rmse']:reasons.append('covariance')
    if max(v['gaussian_cf_unbiased'] for v in views)>c['max_gaussian_cf']:reasons.append('gaussianity')
    if metric['observation_reconstruction_mse']>c['max_reconstruction_ratio']*baseline['observation_reconstruction_mse']:reasons.append('observation_information_proxy')
    if method=='E' and not metric['signal_valid']:reasons.append('identifying_signal')
    key='dsreg_loss' if method=='D' else 'higher_loss'
    improvement=1-metric[key]/max(baseline[key],1e-12)
    if improvement<c['min_regularizer_improvement']:reasons.append('insufficient_unlabeled_penalty_improvement')
    return dict(eligible=not reasons,reasons=reasons,relative_improvement=improvement,score=metric[key])
