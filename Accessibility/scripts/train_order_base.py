"""Fresh five-factor JEPA and label-free recovery; no downstream labels."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT,save,sha,whitening
from src.order_world import OrderWorld,stream
from src.models import load,encode
from src.moments import recover
from nonlinear_pilot import train


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--index',type=int,required=True)
    p.add_argument('--phase',choices=['smoke','confirm'],required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/order_generalization.json')
    a=p.parse_args();cfg=json.loads(a.config.read_text());namespace=cfg[a.phase+'_namespace']
    if not torch.cuda.is_available():raise RuntimeError('Use the Slurm GPU allocation')
    assert len(cfg['world']['rho'])==5
    for key in ['renderer_config_path','encoder_config_path']:
        assert (ROOT.parent/cfg['base'][key]).is_file()
    out=a.output/f'seed_{a.index:02d}';out.mkdir(parents=True,exist_ok=False)
    cfg['base']['checkpoint_manifest_path']=str((out/'manifest.json').resolve())
    world=OrderWorld(cfg['world'],namespace,a.index)
    s=stream(namespace,'encoder',a.index)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    sources=[ROOT/'src/order_world.py',ROOT/'src/nonlinear_world.py',ROOT/'src/data.py',
             ROOT/'src/models.py',ROOT/'src/objectives.py',ROOT/'src/moments.py',
             ROOT/'scripts/nonlinear_pilot.py',Path(__file__),a.config.resolve()]
    hashes={str(f.relative_to(ROOT.parent)):sha(f) for f in sources}
    save(out/'manifest.json',dict(config=cfg,source_hashes=hashes,namespace=namespace,index=a.index,
         encoder_seed=s,job_id=os.getenv('SLURM_JOB_ID'),latent_labels_used=False))
    started=time.monotonic();train(out,world,s,'jepa',cfg)
    model,_=load(out/'encoder.pt');rc=cfg['recovery']
    x=world.observation_pairs(rc['preprocess_n'],'axis_normalization')[0]
    mean,white,eig=whitening(encode(model,x))
    samples=[world.observation_pairs(rc[key],split)[0] for key,split in
             [('n','axis_fit'),('selection_n','axis_select'),('diagnostic_n','axis_diagnostic')]]
    codes=[(encode(model,x)-mean)@white for x in samples]
    args=[v for u,x in zip(codes,samples) for v in (u,x[:,-1])]
    rotations,info=recover(*args,seed=stream(namespace,'recovery',a.index))
    np.savez_compressed(out/'recovery.npz',mean=mean,whitening=white,original=np.eye(5),recovered=rotations['residual_joint'])
    assert all(sha(ROOT.parent/f)==h for f,h in hashes.items())
    save(out/'base_complete.json',dict(complete=True,namespace=namespace,index=a.index,config=cfg,
         checkpoint_sha256=sha(out/'encoder.pt'),recovery_sha256=sha(out/'recovery.npz'),
         recovery_diagnostics=info,normalization_eigenvalues=eig,seconds=time.monotonic()-started))
    print(json.dumps(dict(complete=True,index=a.index,seconds=time.monotonic()-started)),flush=True)


if __name__=='__main__':main()
