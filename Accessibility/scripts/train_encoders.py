import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path
import platform
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT,config,cases,name,save,seed,sha
from src.data import World
from src.models import Encoder,encode
from src.objectives import objective,population_metrics

def train(job):
    world,architecture,method,s,cfg,out,device=job
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    folder=Path(out)/name(world,architecture,method,s);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():
        old=json.loads((folder/'complete.json').read_text())
        assert old['checkpoint_sha256']==sha(folder/'final.pt')
        return old
    settings=cfg['training'];w=World(world);d=w.d
    x=w.observation_pairs(settings['preprocessing_n'],'normalization',s).reshape(-1,len(w.observe(np.zeros((1,d)))[0]))
    constructor=dict(inputs=x.shape[1],d=d,architecture=architecture,width=settings['width'],mean=x.mean(0),std=np.maximum(x.std(0),1e-6),seed=s)
    model=Encoder(**constructor).to(device);initial={k:v.clone() for k,v in model.state_dict().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    vg=torch.Generator().manual_seed(seed('directions',s,world['name']))
    vx=torch.tensor(w.observation_pairs(settings['validation_n'],'validation',s),dtype=torch.float32,device=device)
    validation_dirs=torch.randn(d,64,generator=torch.Generator().manual_seed(927));validation_dirs/=validation_dirs.norm(dim=0);validation_dirs=validation_dirs.to(device)
    history=[];started=time.monotonic()
    for step in range(settings['steps']):
        x=torch.tensor(w.observation_pairs(settings['batch'],'train',seed(s,step)),dtype=torch.float32,device=device)
        z=model(x);directions=torch.randn(d,settings['slices'],generator=vg);directions/=directions.norm(dim=0);directions=directions.to(device)
        loss,task,reg=objective(z,method,directions,settings['lambda'])
        opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        if not torch.isfinite(loss) or not torch.isfinite(gn):raise FloatingPointError((folder,step))
        opt.step()
        if step==0 or (step+1)%settings['log_every']==0 or step+1==settings['steps']:
            with torch.no_grad():
                # Evaluate at the training batch size; larger batch scaling would change SIGReg's weight.
                values=[float(objective(model(vx[:,i:i+settings['batch']]),method,validation_dirs,settings['lambda'])[0]) for i in range(0,len(vx[0]),settings['batch'])]
            history.append(dict(step=step+1,training_loss=float(loss.detach()),task=float(task.detach()),sigreg=float(reg.detach()),gradient_norm=float(gn),validation_loss=float(np.mean(values))))
            save(folder/'progress.json',dict(history=history,seconds=time.monotonic()-started))
    model.eval();tx=w.observation_pairs(settings['test_n'],'ssl_test',s)
    z=np.stack([encode(model,v) for v in tx]);metrics=population_metrics(z,seed('fresh_slices',s))
    checkpoint=dict(constructor=constructor,state=model.state_dict(),optimizer=opt.state_dict(),world=w.metadata(),method=method,seed=s,step=settings['steps'],config=cfg)
    torch.save(checkpoint,folder/'final.pt')
    result=dict(run=folder.name,device=device,world=world['name'],architecture=architecture,method=method,seed=s,
                seconds=time.monotonic()-started,history=history,metrics=metrics,
                parameter_update_norm=float(sum((v-initial[k]).square().sum() for k,v in model.state_dict().items() if k in initial).sqrt()),
                training_covariance_ridge=settings['cross_covariance_ridge'],training_singular_value_clipping=False,
                checkpoint_sha256=sha(folder/'final.pt'),parameter_count=sum(p.numel() for p in model.parameters()))
    save(folder/'complete.json',result)
    print(json.dumps(dict(run=folder.name,seconds=result['seconds'],final_validation=history[-1]['validation_loss'])),flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--output',type=Path,default=ROOT/'results/learned_jepa');p.add_argument('--workers',type=int,default=4);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    cfg=config(a.config)
    if a.device=="cuda":
        if not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
        if a.workers!=1:raise ValueError("Use --workers 1 for one allocated GPU")
    if a.smoke:cfg['training'].update(steps=5,validation_n=256,test_n=512);cfg['seeds']=[0];cfg['worlds']=cfg['worlds'][:1];cfg['architectures']=['mlp']
    else:
        prior=json.loads((ROOT/'reproduction/comparison.json').read_text())
        assert prior['all_executed'],'Run unchanged reproduction first'
    a.output.mkdir(parents=True,exist_ok=True)
    source={str(f.relative_to(ROOT)):sha(f) for f in list((ROOT/'src').glob('*.py'))+[Path(__file__)]}
    manifest=dict(config=cfg,source_hashes=source,environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device=a.device,gpu=torch.cuda.get_device_name(0) if a.device=="cuda" else None,slurm_job_id=os.environ.get("SLURM_JOB_ID")),selection='fixed final update; no factor labels or test scores',jobs=len(list(cases(cfg))))
    if (a.output/'manifest.json').exists():assert json.loads((a.output/'manifest.json').read_text())==manifest
    save(a.output/'manifest.json',manifest)
    jobs=[(*case,cfg,str(a.output),a.device) for case in cases(cfg)]
    if a.workers==1:results=[train(job) for job in jobs]
    else:
        with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:results=list(pool.map(train,jobs))
    save(a.output/'summary.json',dict(complete=True,runs=results))

if __name__=='__main__':main()
