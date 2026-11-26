"""D1: increasing supervised diagnostic capacity on frozen Experiment B encoders."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import save, seed as random_seed
from src.track_common import frozen_world, standardize
from src.diagnostic_decoders import ridge_predict, kernel_predict, neural_predict


def run(out, seed, phase, device, quick=False):
    world,codes,z,cfg,provenance = frozen_world(seed,phase,device,quick)
    out.mkdir(parents=True,exist_ok=False)
    targets = {k:np.column_stack((a,np.column_stack([world.scalar(a[:,i],i) for i in range(5)]),world.targets(a,{})))
               for k,a in z.items() if k in ['label_train','label_validation','test']}
    budgets = [16,32,64,128,512,4096,16384] if not quick else [16,128]
    rows = []
    noise_rng = np.random.default_rng(random_seed(seed,'D1_noise'))
    noise = {k:noise_rng.normal(scale=np.sqrt(.1),size=targets[k].shape) for k in ['label_train','label_validation']}
    save(out/'manifest.json',dict(seed=seed,phase=phase,quick=quick,supervised_diagnostic=True,
         provenance=provenance,budgets=budgets,observed=world.observed,
         targets=['factors:0:5','scalar_functions:5:10','pair_targets:10:20'],
         scope='Finite-reader risk is an upper bound on Bayes risk, never proof of information loss.'))
    for representation in ['observations','jepa_raw','jepa_dsreg','jepa_higher','ica']:
        data,normalization = standardize(codes[representation])
        for n in budgets:
            fit = data['label_train'][:n]
            val = data['label_validation'][:n]
            y = targets['label_train'][:n]+(noise['label_train'][:n] if n<=512 else 0)
            vy = targets['label_validation'][:n]+(noise['label_validation'][:n] if n<=512 else 0)
            for decoder in ['linear','rbf','mlp64','mlp128x2','mlp256x3']:
                start = time.monotonic()
                s = random_seed(seed,n,decoder)
                if decoder=='linear':
                    pred,state = ridge_predict(fit,y,val,vy,data['test'])
                elif decoder=='rbf':
                    pred,state = kernel_predict(fit,y,val,vy,data['test'],s,centers=64 if quick else 512)
                else:
                    hidden = {'mlp64':[64],'mlp128x2':[128,128],'mlp256x3':[256,256,256]}[decoder]
                    pred,state = neural_predict(fit,y,val,vy,data['test'],s,hidden,2 if quick else 1500,device)
                error = np.mean((pred-targets['test'])**2,axis=0)
                assert np.isfinite(error).all()
                file = out/f'{representation}_{decoder}_{n}.pt'
                torch.save(dict(state=state,normalization=normalization),file)
                rows.append(dict(representation=representation,decoder=decoder,n=n,
                    validation_labels=n,noisy=n<=512,mse=error,seconds=time.monotonic()-start,
                    validation_mse=state['validation_mse']))
            print(representation,n,flush=True)
    save(out/'complete.json',dict(complete=True,rows=rows,seed=seed,quick=quick))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--phase',choices=['smoke','confirmation'],required=True)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--cpu',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.output,a.seed,a.phase,'cpu' if a.cpu else 'cuda',a.quick)
