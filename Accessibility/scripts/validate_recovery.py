"""Anchor selection and exact-code structural controls; one seed per Slurm task."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT, save, seed, sha, whitening, haar
from src.data import World
from src.nonlinear_world import NonlinearWorld
from src.validation_design import AnchorRemovedWorld, structural_map, structural_derivative
from src.baselines import dependency_matrix
from src.anchor_selection import recover_anchors
from src.models import load, encode
from src.moments import oracle_rotation
from src.objectives import population_metrics
from recover_axes import evaluate_axes
from evaluate_probes import downstream
from followup import dsreg_fits, digest, task_fingerprints, _local_jacobians
from validate_reliability import snapshot


def freeze(folder, rotations, diagnostics, **state):
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'axes.npz',**state,**rotations)
    save(folder/'fit.json',dict(diagnostics=diagnostics,latent_labels_used=False))
    return sha(folder/'axes.npz')


def evaluate_rotations(rotations, cal, zcal, test, ztest):
    rotations=dict(rotations,oracle_rotation=oracle_rotation(cal,zcal))
    metrics={k:evaluate_axes(cal@q,zcal,test@q,ztest) for k,q in rotations.items()}
    premise=float(np.mean((test@rotations['oracle_rotation']-ztest)**2))
    return rotations,metrics,premise


def anchors(root,out,cfg,s):
    rc=cfg['recovery']; ac=cfg['anchors']; results=[]
    for condition in ac['conditions']:
        w=(NonlinearWorld if condition=='available' else AnchorRemovedWorld)(cfg['worlds'][0])
        modelpath=root/'A'/f's{s}'/('jepa' if condition=='available' else 'jepa_removed')/'encoder.pt'
        fingerprint=sha(modelpath); model,_=load(modelpath)
        normalization=w.observation_pairs(rc['preprocess_n'],'axis_normalization',s)[0]
        mean,white,eigen=whitening(encode(model,normalization))
        code=lambda x:(encode(model,x)-mean)@white
        xmean=normalization.mean(0); xstd=np.maximum(normalization.std(0),1e-8)
        samples=[w.observation_pairs(rc[k],split,s)[0] for k,split in
                 [('n','axis_fit'),('selection_n','axis_select'),('diagnostic_n','axis_diagnostic')]]
        codes=[code(x) for x in samples]
        normalized=[(x-xmean)/xstd for x in samples]
        # Identical noise across amplitudes; adding/removing a final coordinate
        # does not change the other noise columns.
        noise=[np.random.default_rng(seed('anchor_noise',s,split)).normal(size=(len(x),w.d+1))[:,:x.shape[1]]
               for split,x in zip(['fit','select','diagnostic'],samples)]
        for strength in ac['signal']:
            for sigma in ac['noise']:
                started=time.monotonic()
                observations=[strength*x+sigma*e for x,e in zip(normalized,noise)]
                arguments=[v for pair in zip(codes,observations) for v in pair]
                rotations,info=recover_anchors(*arguments,seed('automatic',s),ac['random_candidates'],condition=='available')
                name=f'{condition}_signal{strength:g}_noise{sigma:g}'
                folder=out/name
                frozen=freeze(folder,rotations,info,mean=mean,whitening=white,observation_mean=xmean,observation_std=xstd)
                xc,zc,_=w.evaluation_pairs(rc['preprocess_n'],'axis_evaluation_calibration',s)
                xt,zt,_=w.evaluation_pairs(rc['diagnostic_n'],'axis_evaluation_test',s)
                rotations,metrics,premise=evaluate_rotations(rotations,code(xc[0]),zc[0],code(xt[0]),zt[0])
                clean=strength==1. and sigma==0.
                rows=downstream(w,s,cfg['probes'],code,rotations) if clean else []
                quality=None
                if clean:
                    views=w.observation_pairs(cfg['training']['test_n'],'ssl_test',s)
                    quality=population_metrics(np.stack([code(x) for x in views]),seed('fresh_slices',s))
                result=dict(seed=s,condition=condition,strength=strength,noise=sigma,metrics=metrics,rows=rows,
                    orthogonal_premise_mse=premise,quality=quality,diagnostics=info,
                    source_checkpoint=str(modelpath.relative_to(root)),representation_sha256=fingerprint,
                    axes_sha256=frozen,normalization_eigenvalues=eigen,
                    data_hashes=[digest(x,u) for x,u in zip(samples,codes)],
                    downstream_fingerprints=task_fingerprints(w,s,cfg['probes']) if clean else [],
                    seconds=time.monotonic()-started)
                assert sha(modelpath)==fingerprint and sha(folder/'axes.npz')==frozen
                save(folder/'complete.json',result)
                results.append(dict(run=name,sha256=sha(folder/'complete.json')))
                print(json.dumps(dict(seed=s,condition=name,automatic=metrics['automatic']['pair_product_mse'])),flush=True)
    return results


def structural(out,cfg,s):
    rc=cfg['recovery']; plan=cfg['structural']; d=plan['dimension']; results=[]
    # Same latent examples and rotation across layouts, signal settings and n.
    w=World(dict(name='validation_structural',rho=[.9,.7,.4,.15],observation='gaussian'))
    q=haar(d,np.random.default_rng(seed('validation_code',s)))
    for n in plan['budgets']:
        for layout in plan['layouts']:
            for signal in plan['signals']:
                started=time.monotonic()
                def sample(count,split):
                    total=max(plan['budgets']) if split=='axis_fit' else count
                    z=w.evaluation_pairs(total,split,s)[1][0][:count]
                    return structural_map(z,layout,signal),z@q
                norm,_=sample(rc['preprocess_n'],'axis_normalization')
                xm,xs=norm.mean(0),np.maximum(norm.std(0),1e-8)
                blocks=[sample(count,split) for count,split in [(n,'axis_fit'),(rc['selection_n'],'axis_select'),(rc['diagnostic_n'],'axis_diagnostic')]]
                arguments=[v for x,u in blocks for v in (u,(x-xm)/xs)]
                rotations,info=recover_anchors(*arguments,seed('automatic',s),cfg['anchors']['random_candidates'])
                (x,u),(vx,vu),(dx,du)=blocks
                dsrot,dsinfo=dsreg_fits(u,x,vu,vx,s,rc,cfg['dsreg_extended'])
                rotations.update(dsrot); info.update(dsinfo)
                name=f'{layout}_{signal}_n{n}'; folder=out/name
                frozen=freeze(folder,rotations,info,observation_mean=xm,observation_std=xs)
                zcal=w.evaluation_pairs(rc['preprocess_n'],'axis_evaluation_calibration',s)[1][0]
                ztest=w.evaluation_pairs(rc['diagnostic_n'],'axis_evaluation_test',s)[1][0]
                rotations,metrics,premise=evaluate_rotations(rotations,zcal@q,zcal,ztest@q,ztest)
                # Post-freeze local Jacobian errors against the known generator.
                generator=torch.Generator().manual_seed(seed('dsreg_validation',s))
                indices=torch.randperm(len(vu),generator=generator)[:rc['dsreg_anchors']]
                local=_local_jacobians(torch.tensor(vu,dtype=torch.float32),torch.tensor(vx,dtype=torch.float32),indices,
                                      k=rc['dsreg_neighbors'],ridge=.001,chunk_size=64).numpy()
                zval=vu@q.T
                exact=np.einsum('pi,ni,ij->npj',dependency_matrix(d,layout),structural_derivative(zval[indices.numpy()],signal),q)
                analytic=dict(relative_jacobian_error=float(np.linalg.norm(local-exact)/np.linalg.norm(exact)),
                    estimated_l1={k:float(np.mean(abs(local@r))) for k,r in rotations.items()},
                    exact_l1={k:float(np.mean(abs(exact@r))) for k,r in rotations.items()},
                    evaluation_only=True)
                result=dict(seed=s,layout=layout,signal=signal,n=n,metrics=metrics,diagnostics=info,
                    analytic_diagnostics=analytic,orthogonal_premise_mse=premise,axes_sha256=frozen,
                    data_hashes=[digest(x,u) for x,u in blocks],code_hashes=[digest(u) for _,u in blocks],
                    fit_sample_count=n,selection_sample_count=rc['selection_n'],diagnostic_sample_count=rc['diagnostic_n'],
                    normalization_sample_count=rc['preprocess_n'],seconds=time.monotonic()-started)
                assert sha(folder/'axes.npz')==frozen
                save(folder/'complete.json',result);results.append(dict(run=name,sha256=sha(folder/'complete.json')))
                print(json.dumps(dict(seed=s,world=name,automatic=metrics['automatic']['pair_product_mse'],dsreg=metrics['dsreg_extended']['pair_product_mse'])),flush=True)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['B','C'],required=True)
    p.add_argument('--index',type=int,required=True);p.add_argument('--config',type=Path,default=ROOT/'configs/validation.json')
    a=p.parse_args();cfg=json.loads(a.config.read_text());s=cfg['seeds'][a.index]
    out=a.root/a.phase/f's{s}'
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(1); snapshot(out,cfg,'docs/protocols/VALIDATION_PROTOCOL.md')
    results=anchors(a.root,out,cfg,s) if a.phase=='B' else structural(out,cfg,s)
    save(out/'summary.json',dict(complete=True,seed=s,runs=results))


if __name__=='__main__':main()
