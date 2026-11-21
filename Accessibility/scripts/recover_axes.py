"""Freeze every encoder; fit axis recovery using observations only."""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from src.common import ROOT,config,save,seed,sha,whitening
from src.data import World
from src.models import load,encode
from src.moments import recover,oracle_rotation

def evaluate_axes(cal,zcal,u,z):
    cross=(cal-cal.mean(0)).T@(zcal-zcal.mean(0))/len(cal)
    i,j=linear_sum_assignment(-abs(cross));mapped=np.empty_like(u)
    for a,b in zip(i,j):mapped[:,b]=u[:,a]*np.sign(cross[a,b])
    p,q=np.triu_indices(u.shape[1],1)
    return dict(axis_mse=float(np.mean((mapped-z)**2)),pair_product_mse=float(np.mean((mapped[:,p]*mapped[:,q]-z[:,p]*z[:,q])**2)),
                naming='signed permutation on separate evaluation-only calibration split')

def job(args):
    folder,out,cfg=args;folder=Path(folder);out=Path(out)/folder.name;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    torch.set_num_threads(1);start=time.monotonic();model,payload=load(folder/'final.pt');w=World(payload['world']['spec']);s=payload['seed'];rc=cfg['recovery']
    fingerprint=sha(folder/'final.pt')
    def sample(n,split):
        x=w.observation_pairs(n,split,s)[0];return x,encode(model,x)
    _,h=sample(rc['preprocess_n'],'axis_normalization');mean,white,eig=whitening(h)
    blocks=[sample(rc[key],split) for key,split in [('n','axis_fit'),('selection_n','axis_select'),('diagnostic_n','axis_diagnostic')]]
    u,vu,du=[(h-mean)@white for x,h in blocks];t,vt,dt=[w.public_anchor(x) for x,h in blocks]
    rotations,info=recover(u,t,vu,vt,du,dt,seed('recovery',s,w.spec['name']))
    # Official vendored optimizer through the existing observation-only local-Jacobian adapter.
    sys.path.insert(0,str(ROOT.parent/'CompositionalMVP'))
    from image_dsreg_adapter import fit_from_images
    ds=fit_from_images(u,blocks[0][0],s,n_anchors=rc['dsreg_anchors'],k=rc['dsreg_neighbors'],steps=rc['dsreg_steps'],restarts=rc['dsreg_restarts'],whiten_input=False)
    rotations['dsreg']=ds.weight.numpy().astype(float);info['dsreg']=ds.info
    # Commit label-free fitted rotations BEFORE opening latent evaluation metadata.
    np.savez_compressed(out/'unlabeled_axes.npz',mean=mean,whitening=white,**rotations)
    save(out/'unlabeled_fit.json',dict(checkpoint_sha256=fingerprint,diagnostics=info,latent_labels_used=False))
    unlabel_hash=sha(out/'unlabeled_axes.npz')
    x,z,_=w.evaluation_pairs(rc['preprocess_n'],'axis_evaluation_calibration',s)
    cal=(encode(model,x[0])-mean)@white
    oracle=oracle_rotation(cal,z[0]);rotations['oracle_rotation']=oracle
    x2,z2,_=w.evaluation_pairs(rc['diagnostic_n'],'axis_evaluation_test',s);test=(encode(model,x2[0])-mean)@white
    metrics={key:evaluate_axes(cal@r,z[0],test@r,z2[0]) for key,r in rotations.items()}
    premise=float(np.mean((test@oracle-z2[0])**2))
    np.savez_compressed(out/'axes.npz',mean=mean,whitening=white,**rotations)
    result=dict(run=folder.name,checkpoint_sha256=fingerprint,unlabeled_archive_sha256=unlabel_hash,
                axes_sha256=sha(out/'axes.npz'),metrics=metrics,orthogonal_premise_mse=premise,
                diagnostics=info,seconds=time.monotonic()-start,
                oracle_scope='evaluation-only best rotation, not an upper bound when code is nonlinear',normalization_eigenvalues=eig)
    assert sha(folder/'final.pt')==fingerprint and sha(out/'unlabeled_axes.npz')==unlabel_hash
    save(out/'complete.json',result);print(json.dumps(dict(run=folder.name,seconds=result['seconds'],premise= premise)),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'results/learned_jepa');p.add_argument('--output',type=Path,default=ROOT/'results/axis_recovery');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    cfg=json.loads((a.input/'manifest.json').read_text())['config'];a.output.mkdir(parents=True,exist_ok=True)
    folders=sorted(p.parent for p in a.input.glob('*/complete.json'))
    manifest=dict(config=cfg,source_sha256=sha(__file__),checkpoints={p.name:sha(p/'final.pt') for p in folders},expected=len(folders))
    save(a.output/'manifest.json',manifest)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:results=list(pool.map(job,[(str(p),str(a.output),cfg) for p in folders]))
    save(a.output/'summary.json',dict(complete=True,runs=results))
