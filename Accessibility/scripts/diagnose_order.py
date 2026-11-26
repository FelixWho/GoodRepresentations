"""Saved-checkpoint scale, covariance-selection and pair-allocation diagnostics."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.linalg import eigh
import torch
from src.common import ROOT,save,sha
from src.models import load,encode
from src.order_world import OrderWorld,stream
from src.order_features import bounded_parameters,features,capped_ridge,error_from_moments
from src.reusable import whitening
from evaluate_order import targets,digest


def fit_maps(u,views,ref,oldheads,cutoff):
    params=bounded_parameters()
    h=lambda x:features(x,'hermite',params)
    reference=h(ref);train=h(u);other=h(views)
    mean,wbase,_=whitening(ref,cutoff)
    base=ref-mean
    # Orthogonalize candidate head functions against retained primitives under
    # the actual reference law, then solve in supported covariance directions.
    beta=np.linalg.lstsq(base,reference-reference.mean(0),rcond=cutoff)[0]
    residual=reference-reference.mean(0)-base@beta
    diff=train-other-(u-views)@beta
    _,w,eig=whitening(residual[:,:90],cutoff)
    if w.shape[1]<30:raise ValueError('Actual pair bank rank below 30')
    delta=diff[:,:90]@w;_,v=eigh(delta.T@delta/len(delta),subset_by_index=[0,29])
    global_projection=w@v
    balanced=np.zeros((90,30));ranks=[]
    for i in range(10):
        sl=slice(9*i,9*(i+1));_,wp,ep=whitening(residual[:,sl],cutoff);ranks.append(wp.shape[1])
        if wp.shape[1]<3:raise ValueError('A pair cannot support its three allocated features')
        d=diff[:,sl]@wp;_,v=eigh(d.T@d/len(d),subset_by_index=[0,2])
        balanced[sl,3*i:3*i+3]=wp@v
    def augmented(x,a):
        b=h(x)-reference.mean(0)-(x-mean)@beta
        return np.column_stack((x,b[:,:90]@a))
    maps={}
    for name in ['selected','hard']:
        a=oldheads['h360_m30_lambda10' if name=='selected' else 'hard_m30']
        f=lambda x,a=a:np.column_stack((x,h(x)@a))
        maps[name+'_reference']=(f,False)
        maps[name+'_actual_whitened']=(f,True)
    maps['actual_covariance_refit']=(lambda x:augmented(x,global_projection),True)
    maps['equal_pair_capacity']=(lambda x:augmented(x,balanced),True)
    return maps,dict(base_mean=mean,residual_mean=reference.mean(0),residual_beta=beta,
        covariance_eigenvalues=eig,refit_projection=global_projection,balanced_projection=balanced,pair_ranks=ranks)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    cfg=json.loads((ROOT/'configs/reusable_interactions.json').read_text());source=Path(cfg['base_root'])/f'seed_{a.seed:02d}'
    previous=json.loads((source/'heads/complete.json').read_text());oc=previous['config']
    out=a.output/'old_diagnostics'/f'seed_{a.seed:02d}';out.mkdir(parents=True,exist_ok=False)
    assert sha(source/'encoder.pt')==json.loads((source/'base_complete.json').read_text())['checkpoint_sha256']
    torch.set_num_threads(1);model,_=load(source/'encoder.pt');state=np.load(source/'recovery.npz')
    world=OrderWorld(oc['world'],previous['namespace'],a.seed)
    def code(x):return (encode(model,x)-state['mean'])@state['whitening']@state['recovered']
    fit=world.observation_pairs(oc['fit_pairs'],'head_fit');u,views=map(code,fit)
    zref=world.reference(oc['reference_n'],'world_reference');ref=code(world.observe(zref))
    oldheads=np.load(source/'heads/recovered/heads.npz')
    maps,states=fit_maps(u,views,ref,oldheads,cfg['covariance_cutoff'])
    geometry={}
    for name,(f,normalize) in maps.items():
        r=f(ref)
        mean,w,eig=whitening(r,cfg['covariance_cutoff']) if normalize else (np.zeros(r.shape[1]),np.eye(r.shape[1]),np.linalg.eigvalsh(np.cov(r,rowvar=False,bias=True)))
        geometry[name]=dict(mean=mean,whitening=w,eigenvalues=eig,rank=w.shape[1])
    np.savez_compressed(out/'frozen.npz',**states,**{name+'_'+key:value for name,d in geometry.items() for key,value in d.items()})
    save(out/'frozen.json',dict(targets_used=False,sha256=sha(out/'frozen.npz'),scope='Recovered base; same parity data, targets, noise, budgets and norm bound as old run. Empirical whitening explicitly changes the metric.'))
    z={k:world.parity(n,k,sign) for k,n,sign in [('label_train',max(oc['budgets']),1),('label_validation',max(oc['budgets']),1),('source_test',oc['source_test_n'],1),('target_test',oc['target_test_n'],-1)]}
    for k,v in z.items():assert digest(v)==previous['evaluation_hashes'][k]
    params=bounded_parameters();y={k:targets(v,params) for k,v in z.items()};codes={k:code(world.observe(v)) for k,v in z.items()}
    noise=[]
    for rep in range(oc['noise_repetitions']):
        r=np.random.default_rng(stream(previous['namespace'],f'label_noise_{rep}',a.seed))
        draws=[np.sqrt(oc['noise_variance'])*r.normal(size=(max(oc['budgets']),60)) for _ in range(2)]
        for d in draws:d[:,50:60]=d[:,40:50]
        noise.append(draws)
    result={}
    for name,(f,_) in maps.items():
        g=geometry[name];x={k:(f(v)-g['mean'])@g['whitening'] for k,v in codes.items()}
        moments={}
        for k in ['source_test','target_test']:
            v=np.column_stack((np.ones(len(x[k])),x[k]));moments[k]=(v.T@v/len(v),v.T@y[k]/len(v),(y[k]**2).mean(0))
        values=np.empty((3,5,60,4))
        for i,n in enumerate(oc['budgets']):
            for rep in range(5):
                beta,norm,_,_=capped_ridge(x['label_train'][:n],y['label_train'][:n]+noise[rep][0][:n],x['label_validation'][:n],y['label_validation'][:n]+noise[rep][1][:n],oc['ridge_grid'],oc['norm_bound'])
                es,et=[error_from_moments(beta,*moments[k]) for k in ['source_test','target_test']]
                values[i,rep]=np.column_stack((es,et,et-es,norm))
        result[name]=values
    np.savez_compressed(out/'readouts.npz',**result)
    baseline=np.load(source/'heads/recovered/readout_results.npz');errors={}
    for name,old in [('selected_reference','h360_m30_lambda10'),('hard_reference','hard_m30')]:
        delta=np.max(np.abs(result[name][:,:,:,:3]-baseline[old][:,:,:,:3]));errors[name]=float(delta)
        np.testing.assert_allclose(result[name][:,:,:,:3],baseline[old][:,:,:,:3],rtol=1e-8,atol=1e-9)
    save(out/'complete.json',dict(seed=a.seed,baseline_max_errors=errors,geometry=geometry,config=oc,results_sha256=sha(out/'readouts.npz')))


if __name__=='__main__':main()
