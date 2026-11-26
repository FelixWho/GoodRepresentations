"""One independent seed per Slurm task; training and evaluation stay paired."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT, save, sha
from src.nonlinear_world import NonlinearWorld
from src.validation_design import AnchorRemovedWorld
from nonlinear_pilot import train, evaluate


def snapshot(out, cfg, protocol):
    files = list((ROOT/'src').glob('*.py')) + list((ROOT/'scripts').glob('*.py'))
    files += list((ROOT/'tests').glob('*.py')) + list((ROOT/'slurm').glob('*.slurm'))
    files += [ROOT/'configs/validation.json', ROOT/protocol, ROOT.parent/'CompositionalMVP/image_dsreg_adapter.py']
    files += list((ROOT.parent/'CompositionalMVP/vendor/dsreg/dsreg').glob('*.py'))
    hashes = {str(f.relative_to(ROOT.parent)): sha(f) for f in files}
    save(out/'manifest.json', dict(config=cfg, source_hashes=hashes, job_id=os.getenv('SLURM_JOB_ID'),
         numpy=np.__version__, torch=torch.__version__, latent_labels_used_for_fit=False))
    for name in hashes:
        destination = out/'source_snapshot'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT.parent/name, destination)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--config', type=Path, default=ROOT/'configs/validation.json')
    a=p.parse_args()
    cfg=json.loads(a.config.read_text()); s=cfg['seeds'][a.index]
    out=a.output/'A'/f's{s}'
    if out.exists(): raise FileExistsError(out)
    if not torch.cuda.is_available(): raise RuntimeError('Requires a Slurm GPU allocation')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    snapshot(out,cfg,'docs/protocols/VALIDATION_PROTOCOL.md')
    runs=[]
    for method in cfg['objectives']+cfg['observation_methods']:
        folder=out/method; folder.mkdir()
        if method in cfg['objectives']:
            train(folder,NonlinearWorld(cfg['worlds'][0]),s,method,cfg)
        runs.append(evaluate((str(folder),cfg,s,method)))
    # B needs an encoder trained without the engineered coordinate at any stage.
    folder=out/'jepa_removed'; folder.mkdir()
    train(folder,AnchorRemovedWorld(cfg['worlds'][0]),s,'jepa',cfg)
    save(out/'summary.json',dict(complete=True,seed=s,runs=runs,
         removed_checkpoint_sha256=sha(folder/'encoder.pt')))


if __name__=='__main__': main()
