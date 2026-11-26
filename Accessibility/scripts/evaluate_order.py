"""Stage 1 fixed dictionaries; all representations freeze before latent evaluation."""
import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy
from scipy.linalg import eigvalsh
import torch
from src.common import ROOT,save,sha
from src.models import load,encode
from src.order_world import OrderWorld,stream
from src.order_features import (PAIRS,TRIPLES,META,bounded_parameters,features,fit_heads,
                                full_map,capped_ridge,error_from_moments)
from recover_axes import evaluate_axes


def digest(x):
    h=hashlib.sha256(str(x.shape).encode());h.update(np.ascontiguousarray(x).tobytes());return h.hexdigest()


def targets(z,params):
    t=np.tanh(2*z);sign=np.sign(z)
    smooth=np.column_stack([t[:,i]*t[:,j]/params['tanh2_variance'] for i,j in PAIRS])
    raw=np.column_stack([z[:,i]*z[:,j] for i,j in PAIRS])
    poly=np.column_stack([(z[:,i]**3-3*z[:,i])/np.sqrt(6)*(z[:,j]**2-1)/np.sqrt(2)
                          for i in range(5) for j in range(5) if i!=j])
    pair=np.column_stack([sign[:,i]*sign[:,j] for i,j in PAIRS])
    triple=np.column_stack([np.prod(sign[:,[k for k in range(5) if k not in ij]],axis=1) for ij in PAIRS])
    return np.column_stack((smooth,raw,poly,pair,triple))


def moments(x,y):
    return dict(gram=x.T@x/len(x),cross=x.T@y/len(x),second=np.mean(y*y,axis=0))


def world_diagnostic(c,q):
    eig=eigvalsh((c+c.T)/2)
    valid=bool(eig[0]>1e-10*eig[-1])
    leakage=eigvalsh((q+q.T)/2,(c+c.T)/2) if valid else None
    return dict(covariance_eigenvalues=eig,rank=int(np.sum(eig>1e-10*eig[-1])),
                condition=float(eig[-1]/eig[0]) if eig[0]>0 else None,
                eta=float(max(0.,leakage[-1])) if valid else None,
                normalized_contrast_eigenvalues=leakage,valid=valid,estimated_not_certified=True)


def evaluate_condition(folder,heads,params,cfg,world,code,rot,zdata,noise):
    started=time.monotonic();arrays={};diagnostics={};bank_stats={}
    codes={k:code(z)@rot for k,z in zdata.items() if k not in ('contrast_a','contrast_b')}
    y={k:targets(zdata[k],params) for k in ('label_train','label_validation','source_test','target_test')}
    assert np.array_equal(y['label_train'][:,40:50],y['label_train'][:,50:60])
    # Cache all unique replacement corners before constructing each bank.
    corner={}
    za,zb=zdata['contrast_a'],zdata['contrast_b']
    for order in range(4):
        for subset in combinations(range(5),order):
            z=za.copy();z[:,list(subset)]=zb[:,list(subset)]
            corner[subset]=code(z)@rot
    calibration=world.reference(4096,'factor_calibration')
    cal=code(calibration)@rot
    primitive=evaluate_axes(cal,calibration,codes['reference'],zdata['reference'])
    for bank in ('hermite','bounded','tanh'):
        def bank_features(u):return np.column_stack((u,features(u,bank,params)))
        raw={key:bank_features(codes[key]) for key in ('label_train','label_validation','reference')}
        mean=raw['reference'].mean(0);centered=raw['reference']-mean
        covariance=centered.T@centered/len(centered)
        contrasts={s:bank_features(u) for s,u in corner.items()}
        q=np.zeros_like(covariance)
        for triple in TRIPLES:
            delta=np.zeros_like(contrasts[()])
            for order in range(4):
                for subset in combinations(triple,order):delta+=(-1)**order*contrasts[subset]
            q+=delta.T@delta/(8*len(delta))
        del contrasts
        test={}
        for split in ('source_test','target_test'):
            b=bank_features(codes[split])
            test[split]=moments(np.column_stack((np.ones(len(b)),b)),y[split])
        bank_stats.update({bank+'_covariance':covariance,bank+'_contrast':q,bank+'_mean':mean})
        for name,h in heads.items():
            if h['bank']!=bank:continue
            projection=full_map(h['projection'])
            diagnostics[name]=world_diagnostic(projection.T@covariance@projection,projection.T@q@projection)
            train=raw['label_train']@projection;validation=raw['label_validation']@projection
            lifted=np.zeros((1+projection.shape[0],1+projection.shape[1]));lifted[0,0]=1;lifted[1:,1:]=projection
            projected={k:dict(gram=lifted.T@v['gram']@lifted,cross=lifted.T@v['cross'],second=v['second']) for k,v in test.items()}
            values=np.empty((len(cfg['budgets']),cfg['noise_repetitions'],60,7))
            for j,n in enumerate(cfg['budgets']):
                for rep in range(cfg['noise_repetitions']):
                    yy=y['label_train'][:n]+noise[rep][0][:n]
                    vy=y['label_validation'][:n]+noise[rep][1][:n]
                    beta,norm,penalty,multiplier=capped_ridge(train[:n],yy,validation[:n],vy,cfg['ridge_grid'],cfg['norm_bound'])
                    es=error_from_moments(beta,**projected['source_test'])
                    et=error_from_moments(beta,**projected['target_test'])
                    values[j,rep]=np.column_stack((es,et,et-es,np.sqrt(et)-np.sqrt(es),norm,penalty,multiplier))
            arrays[name]=values
    np.savez_compressed(folder/'evaluation_moments.npz',**bank_stats)
    np.savez_compressed(folder/'readout_results.npz',**arrays)
    save(folder/'diagnostics.json',dict(world=diagnostics,primitive=primitive,
        actual_base_mean=codes['reference'].mean(0),actual_base_covariance=np.cov(codes['reference'],rowvar=False,bias=True),
        data_hashes={k:digest(v) for k,v in codes.items()},seconds=time.monotonic()-started))
    return dict(seconds=time.monotonic()-started,primitive=primitive,methods=len(arrays),
                results_sha256=sha(folder/'readout_results.npz'),diagnostics_sha256=sha(folder/'diagnostics.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,required=True)
    a=p.parse_args();source=a.root/f'seed_{a.index:02d}';base=json.loads((source/'base_complete.json').read_text())
    cfg=base['config'];namespace=base['namespace'];out=source/'heads';out.mkdir(exist_ok=False)
    started=time.monotonic();torch.set_num_threads(1)
    assert sha(source/'encoder.pt')==base['checkpoint_sha256']
    assert sha(source/'recovery.npz')==base['recovery_sha256']
    model,payload=load(source/'encoder.pt');assert payload['constructor']['d']==5
    state=np.load(source/'recovery.npz');world=OrderWorld(cfg['world'],namespace,a.index)
    def encode_x(x):return (encode(model,x)-state['mean'])@state['whitening']
    def code(z):return encode_x(world.observe(z))
    files=[ROOT/'src/order_features.py',ROOT/'src/order_world.py',Path(__file__),ROOT/'src/models.py',
           ROOT/'src/data.py',ROOT/'src/nonlinear_world.py',ROOT/'configs/order_generalization.json',
           ROOT/'docs/protocols/ORDER_GENERALIZATION_PROTOCOL.md',ROOT/'tests/test_order.py']
    hashes={str(f.relative_to(ROOT.parent)):sha(f) for f in files}
    for f in files:
        dest=out/'source_snapshot'/f.relative_to(ROOT.parent);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    params=bounded_parameters();save(out/'basis.json',params)
    observations={k:world.observation_pairs(cfg[n],k) for k,n in [('head_fit','fit_pairs'),('head_validation','validation_pairs')]}
    unlabeled={k:np.stack([encode_x(v) for v in x]) for k,x in observations.items()}
    fitted={};frozen={};selections={}
    for condition in ('original','recovered'):
        folder=out/condition;folder.mkdir()
        fit,validation=[unlabeled[k]@state[condition] for k in ('head_fit','head_validation')]
        heads,selection,grams=fit_heads(fit,validation,params,cfg,
            np.random.default_rng(stream(namespace,'head_projection',a.index)))
        fitted[condition]=heads;selections[condition]=selection
        np.savez_compressed(folder/'heads.npz',**{k:v['projection'] for k,v in heads.items()})
        np.savez_compressed(folder/'alignment_grams.npz',**{k+'_'+split:v[split] for k,v in grams.items() for split in v})
        save(folder/'fit.json',dict(selection=selection,heads={k:{a:b for a,b in v.items() if a!='projection'} for k,v in heads.items()},latent_labels_used=False))
        frozen[condition]=dict(heads_sha256=sha(folder/'heads.npz'),fit_sha256=sha(folder/'fit.json'))
    fit_seconds=time.monotonic()-started
    save(out/'frozen.json',dict(frozen=frozen,unlabeled_hashes={k:digest(v) for k,v in observations.items()},
         checkpoint_sha256=base['checkpoint_sha256'],recovery_sha256=base['recovery_sha256'],source_hashes=hashes,
         namespace=namespace,index=a.index,fit_seconds=fit_seconds,latent_labels_used=False))
    # Evaluator-only true factors are opened only after BOTH bases' heads freeze.
    zdata={k:world.parity(n,k,sign) for k,n,sign in [('label_train',max(cfg['budgets']),1),
        ('label_validation',max(cfg['budgets']),1),('source_test',cfg['source_test_n'],1),('target_test',cfg['target_test_n'],-1)]}
    zdata.update(reference=world.reference(cfg['reference_n'],'world_reference'),
        contrast_a=world.reference(cfg['world_contrast_n'],'world_contrast_a'),
        contrast_b=world.reference(cfg['world_contrast_n'],'world_contrast_b'))
    noise=[]
    for rep in range(cfg['noise_repetitions']):
        rng=np.random.default_rng(stream(namespace,f'label_noise_{rep}',a.index))
        draws=[np.sqrt(cfg['noise_variance'])*rng.normal(size=(max(cfg['budgets']),60)) for _ in range(2)]
        for d in draws:d[:,50:60]=d[:,40:50]
        noise.append(draws)
    summary={}
    for condition in fitted:
        summary[condition]=evaluate_condition(out/condition,fitted[condition],params,cfg,world,code,state[condition],zdata,noise)
        assert sha(out/condition/'heads.npz')==frozen[condition]['heads_sha256']
        assert sha(out/condition/'fit.json')==frozen[condition]['fit_sha256']
    assert all(sha(ROOT.parent/f)==h for f,h in hashes.items())
    save(out/'complete.json',dict(complete=True,index=a.index,namespace=namespace,config=cfg,selection=selections,
        conditions=summary,fit_seconds=fit_seconds,seconds=time.monotonic()-started,
        evaluation_hashes={k:digest(v) for k,v in zdata.items()},noise_hashes=[digest(np.stack(x)) for x in noise],
        dimensions=dict(hermite_interaction=360,hermite_with_univariates=370,bounded=640),
        metric_columns=['source_mse','target_mse','gap','sqrt_gap','norm','ridge','constraint_multiplier'],
        task_families=dict(smooth=[0,10],raw=[10,20],higher_polynomial=[20,40],sign_pair=[40,50],sign_triple=[50,60]),
        runtime=dict(numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,python=sys.version,job=os.getenv('SLURM_JOB_ID'))))
    print(json.dumps(dict(complete=True,index=a.index,seconds=time.monotonic()-started,selection=selections)),flush=True)


if __name__=='__main__':main()
