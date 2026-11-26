"""Evaluate frozen codes: accessibility and paired downstream label efficiency."""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT,save,seed,sha
from src.data import World
from src.models import load,encode
from src.moments import phi2
from src.probes import fit_ridge,evaluate_readouts

def targets(z):
    i,j=np.triu_indices(z.shape[1],1);return np.column_stack((z,z[:,i]*z[:,j]))

def flexible_probe(x,y,vx,vy,tx,settings,random_seed):
    torch.manual_seed(random_seed);mean=x.mean(0);std=np.maximum(x.std(0),1e-6)
    x,vx,tx=[torch.tensor((a-mean)/std,dtype=torch.float32) for a in (x,vx,tx)]
    y,vy=[torch.tensor(a,dtype=torch.float32) for a in (y,vy)]
    width=settings['flex_width'];m=torch.nn.Sequential(torch.nn.Linear(x.shape[1],width),torch.nn.Tanh(),torch.nn.Linear(width,width),torch.nn.Tanh(),torch.nn.Linear(width,y.shape[1]))
    opt=torch.optim.Adam(m.parameters(),lr=.002);g=torch.Generator().manual_seed(random_seed+17);best=None;score=float('inf')
    for step in range(settings['flex_steps']):
        ids=torch.randint(len(x),(256,),generator=g);loss=(m(x[ids])-y[ids]).square().mean();opt.zero_grad();loss.backward();opt.step()
        if (step+1)%100==0 or step+1==settings['flex_steps']:
            with torch.no_grad():v=float((m(vx)-vy).square().mean())
            if v<score:score=v;best={k:p.detach().clone() for k,p in m.state_dict().items()}
    m.load_state_dict(best)
    with torch.no_grad():return m(tx).numpy(),dict(validation_mse=score,steps=settings['flex_steps'])

def accessibility(model,w,s,settings):
    splits=[w.evaluation_pairs(settings[k],split,s) for k,split in [('access_fit_n','probe_fit'),('access_val_n','probe_val'),('access_test_n','probe_test')]]
    records=[]
    for v in range(2):
        codes=[encode(model,x[v]) for x,z,shared in splits];labels=[targets(z[v]) for x,z,shared in splits]
        predictions={}
        for label,features in [('linear',codes),('quadratic',[phi2(x) for x in codes])]:
            (coef,bias),lam=fit_ridge(features[0],labels[0],features[1],labels[1]);predictions[label]=features[2]@coef+bias
        pred,fit=flexible_probe(*[a for pair in zip(codes[:2],labels[:2]) for a in pair],codes[2],settings,seed('probe',s,v))
        predictions['flexible_mlp']=pred
        # Shared S is a separate, irreducibly noisy target.
        (c,b),_=fit_ridge(codes[0],splits[0][2],codes[1],splits[1][2]);shared_error=np.mean((codes[2]@c+b-splits[2][2])**2,axis=0)
        records.append(dict(view=v,errors={k:np.mean((pred-labels[2])**2,axis=0) for k,pred in predictions.items()},
                            target_order=dict(primitive=list(range(w.d)),pairs=list(zip(*np.triu_indices(w.d,1)))),
                            shared_S_linear_mse=shared_error,shared_S_Bayes_mse=1-w.rho,flexible_fit=fit))
    return records

def downstream(w,s,settings,transform,rots):
    rows=[];maxn=max(settings['budgets'])
    for rep in range(settings['repetitions']):
        # All recovery methods and objectives share sampled images, task pair, and label noise.
        splits=[w.evaluation_pairs(n,f'downstream_{split}',seed(s,rep)) for n,split in [(maxn,'train'),(maxn,'val'),(settings['test_n'],'test')]]
        code=[transform(x[0]) for x,z,shared in splits]
        rng=np.random.default_rng(seed('task',w.spec['name'],s,rep));i,j=rng.choice(w.d,2,replace=False);sign=rng.choice([-1.,1.])
        truth=[sign*z[0,:,i]*z[0,:,j] for x,z,shared in splits]
        y=truth[0]+rng.normal(size=maxn);vy=truth[1]+rng.normal(size=maxn)
        for method,r in rots.items():
            u,vu,tu=[a@r for a in code]
            for n in settings['budgets']:
                scores=evaluate_readouts(u[:n],y[:n],vu[:n],vy[:n],tu,truth[2],settings['sparse_terms'])
                for readout,score in scores.items():rows.append(dict(recovery=method,readout=readout,n=n,validation_labels=n,rep=rep,task_pair=[int(i),int(j)],**score))
    return rows

def job(args):
    folder,axispath,out,cfg=args;folder=Path(folder);out=Path(out)/folder.name;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    torch.set_num_threads(1);started=time.monotonic();m,p=load(folder/'final.pt');w=World(p['world']['spec']);s=p['seed'];settings=cfg['probes']
    axesfile=Path(axispath)/folder.name/'axes.npz';fingerprint=sha(folder/'final.pt');afp=sha(axesfile)
    with np.load(axesfile) as data:
        mean,white=data['mean'],data['whitening'];rots={k:data[k] for k in data.files if k not in ('mean','whitening')}
    access=accessibility(m,w,s,settings)
    rows=downstream(w,s,settings,lambda x:(encode(m,x)-mean)@white,rots)
    assert sha(folder/'final.pt')==fingerprint and sha(axesfile)==afp
    result=dict(run=folder.name,checkpoint_sha256=fingerprint,axes_sha256=afp,accessibility=access,rows=rows,seconds=time.monotonic()-started,
                excess_risk='Test MSE against noiseless target, integrating out independent unit-variance label noise',no_pretraining_or_recovery_updates=True)
    save(out/'complete.json',result);print(json.dumps(dict(run=folder.name,seconds=result['seconds'])),flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'results/learned_jepa');p.add_argument('--axes',type=Path,default=ROOT/'results/axis_recovery');p.add_argument('--output',type=Path,default=ROOT/'results/probes');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    cfg=json.loads((a.input/'manifest.json').read_text())['config'];folders=sorted(p.parent for p in a.input.glob('*/complete.json'))
    save(a.output/'manifest.json',dict(config=cfg,script_sha256=sha(__file__),expected=len(folders),label_generation='after encoder and recovery frozen',task='unknown pair; fresh view-0 factors'))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:results=list(pool.map(job,[(str(p),str(a.axes),str(a.output),cfg) for p in folders]))
    save(a.output/'summary.json',dict(complete=True,runs=[dict(run=r['run'],seconds=r['seconds']) for r in results]))
