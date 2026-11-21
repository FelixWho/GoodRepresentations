"""New constructed controls, explicitly separate from original archive reruns."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT,config,save,seed,haar,whitening
from src.data import World
from src.moments import recover,hermite3,residualize,matrices,diagonalize,offdiag,phi2
from src.probes import evaluate_readouts,fit_ridge,sparse_path
from recover_axes import evaluate_axes

def known_first(cfg,out):
    rows=[];null=[];d=64;maxn=max(cfg['probes']['budgets'])
    for rep in range(100):
        rng=np.random.default_rng(seed('known_first_new',rep));q=haar(d-1,rng);idx=int(rng.integers(d-1));sign=rng.choice([-1.,1.])
        x=[rng.normal(size=n)[:,None]*rng.normal(size=(n,d-1)) for n in [maxn,maxn,2048]]
        truth=[sign*a[:,idx] for a in x];y=truth[0]+rng.normal(size=maxn);vy=truth[1]+rng.normal(size=maxn)
        dense_predictions={}
        for basis,r in [('aligned',np.eye(d-1)),('rotated',q)]:
            a,b,c=[v@r for v in x]
            for n in cfg['probes']['budgets']:
                path=sparse_path(a[:n],y[:n],3);k=int(np.argmin([np.mean((b[:n,ix]@co+bi-vy[:n])**2) for ix,co,bi in path]))
                fits={'one_term':path[0],'s_term':path[k],'coordinate_limited':path[min(k,1)]}
                for method,(ix,co,bi) in fits.items():rows.append(dict(task='known_first',d=d,rep=rep,basis=basis,n=n,validation_labels=n,readout=method,excess_mse=float(np.mean((c[:,ix]@co+bi-truth[2])**2)),coordinates=1+len(ix),parameters=1+len(ix)))
                (co,bi),lam=fit_ridge(a[:n],y[:n],b[:n],vy[:n]);pred=c@co+bi;dense_predictions[basis,n]=pred
                for method in ['dense_ridge','rank_two_bilinear']:
                    rows.append(dict(task='known_first',d=d,rep=rep,basis=basis,n=n,validation_labels=n,readout=method,excess_mse=float(np.mean((pred-truth[2])**2)),coordinates=d,parameters=d,lambda_=lam))
        null.append(max(float(np.max(abs(dense_predictions['aligned',n]-dense_predictions['rotated',n]))) for n in cfg['probes']['budgets']))
    assert max(null)<1e-8
    save(out/'known_first.json',dict(kind='new constructed experiment',repetitions=100,rows=rows,dense_invariance_max=max(null),rank_two_note='G times a fitted dense linear combination; same class as dense known-first learner'))

def unknown_pair(cfg,out):
    rows=[];d=64;maxn=max(cfg['probes']['budgets']);null=[]
    for rep in range(cfg['probes']['constructed_unknown_repetitions']):
        rng=np.random.default_rng(seed('unknown_pair_new',rep));q=haar(d,rng);i,j=rng.choice(d,2,replace=False)
        x=[rng.normal(size=(n,d)) for n in [maxn,maxn,2048]];truth=[a[:,i]*a[:,j] for a in x]
        y=truth[0]+rng.normal(size=maxn);vy=truth[1]+rng.normal(size=maxn);risks={}
        for basis,r in [('aligned',np.eye(d)),('rotated',q)]:
            a,b,c=[v@r for v in x]
            for n in cfg['probes']['budgets']:
                scores=evaluate_readouts(a[:n],y[:n],b[:n],vy[:n],c,truth[2]);risks[basis,n]=scores['dense_ridge']['excess_mse']
                for method,score in scores.items():rows.append(dict(task='unknown_pair',d=d,rep=rep,basis=basis,n=n,validation_labels=n,readout=method,**score))
        null.append(max(abs(risks['aligned',n]-risks['rotated',n]) for n in cfg['probes']['budgets']))
        print('unknown pair',rep,flush=True)
    assert max(null)<1e-8
    save(out/'unknown_pair.json',dict(kind='new constructed experiment',repetitions=cfg['probes']['constructed_unknown_repetitions'],rows=rows,dense_invariance_risk_max=max(null)))

def recovery_controls(cfg,out):
    sys.path.insert(0,str(ROOT.parent/'CompositionalMVP'))
    from image_dsreg_adapter import fit_from_images
    rows=[];probe_rows=[];settings=cfg['recovery'];n=settings['n'];d=8
    for mode in ['cubic','nonpolynomial','none','repeated','quartic','weak']:
        for rep in range(12):
            rng=np.random.default_rng(seed('new_recovery',rep));q=haar(d,rng)
            w=World(dict(name='control_'+mode,rho=[.5]*d,observation='nonlinear',anchor='cubic' if mode=='weak' else mode,anchor_strength=.02 if mode=='weak' else 1.))
            zp=rng.normal(size=(4096,d));mean,white,eig=whitening(zp@q)
            z=[rng.normal(size=(nn,d)) for nn in [n,4096,4096,4096,4096]]
            u=[(a@q-mean)@white for a in z];t=[w.anchor(a) for a in z]
            rots,info=recover(u[0],t[0],u[1],t[1],u[2],t[2],seed('control_fit',rep))
            ds=fit_from_images(u[0],w.observe(z[0]),rep,n_anchors=128,k=128,steps=150,restarts=2,whiten_input=False)
            rots['dsreg']=ds.weight.numpy().astype(float)
            # Exact Q is evaluation-only and includes finite-whitening error.
            rots['oracle_rotation']=q.T
            res,_=residualize(u[0],t[0]);tensor=hermite3(u[0],res)
            vectors=rng.normal(size=(int(np.ceil(np.log2(d))),d));vectors/=np.linalg.norm(vectors,axis=1)[:,None]
            rm=matrices(tensor,vectors);rots['residual_log_contractions'],ri=diagonalize(rm,np.eye(d))
            for method,r in rots.items():
                record=dict(mode=mode,rep=rep,method=method,**evaluate_axes(u[3]@r,z[3],u[4]@r,z[4]),
                            heldout_relative_offdiag=info.get(method,{}).get('heldout_relative_offdiag'),
                            orthogonality_error=float(np.linalg.norm(r.T@r-np.eye(d))))
                rows.append(record)
            # Constructed recovered axes -> fresh unknown-pair readouts, all budgets, same noise.
            if mode in ('cubic','nonpolynomial') and rep<5:
                zz=[rng.normal(size=(nn,d)) for nn in [512,512,2048]];uu=[(a@q-mean)@white for a in zz]
                i,j=rng.choice(d,2,replace=False);truth=[a[:,i]*a[:,j] for a in zz]
                y=truth[0]+rng.normal(size=512);vy=truth[1]+rng.normal(size=512)
                for method,r in rots.items():
                    a,b,c=[v@r for v in uu]
                    for budget in cfg['probes']['budgets']:
                        scores=evaluate_readouts(a[:budget],y[:budget],b[:budget],vy[:budget],c,truth[2])
                        for readout,score in scores.items():probe_rows.append(dict(mode=mode,rep=rep,recovery=method,readout=readout,n=budget,**score))
            save(out/'recovery_progress.json',dict(mode=mode,rep=rep,rows=len(rows)))
        print('recovery controls',mode,flush=True)
    # Repeated profiles make a specific single contraction uninformative; full joint family still identifies axes.
    q=haar(8,np.random.default_rng(17));tensor=np.einsum('ir,jr,kr->ijk',q,q,q);v=q@np.ones(8)
    m=matrices(tensor,v[None])[0];np.testing.assert_allclose(m,np.eye(8),atol=1e-12)
    save(out/'recovery_controls.json',dict(kind='new constructed QZ, independently estimated whitening',repetitions=12,rows=rows,
         negative_control_interpretation='No/weak cubic signal violates or weakens identification. Equal amplitudes do NOT destroy joint identification; a repeated single-contraction profile does. Mixed quartic terms are invisible at population Hermite order3 but increase estimator noise.',
         repeated_single_profile_eigenvalues=np.linalg.eigvalsh(m),log_contractions=3))
    save(out/'recovered_axis_probes.json',dict(kind='new constructed recovered axes -> unknown-pair probes',rows=probe_rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['known','unknown','recovery'],required=True);p.add_argument('--config');p.add_argument('--output',type=Path,default=ROOT/'results/controls');a=p.parse_args();torch.set_num_threads(1)
    cfg=config(a.config);out=a.output;out.mkdir(parents=True,exist_ok=True)
    {'known':known_first,'unknown':unknown_pair,'recovery':recovery_controls}[a.part](cfg,out)
