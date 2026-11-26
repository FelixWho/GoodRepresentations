"""Small dispatcher for independently gated research tracks."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.common import read_json


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--track',required=True)
    p.add_argument('--phase',required=True)
    p.add_argument('--index',type=int,required=True)
    a = p.parse_args()
    cfg = read_json(a.output/'config.json')
    seed = cfg[a.track][a.phase+'_seeds'][a.index]
    out = a.output/a.track/a.phase/f'seed_{seed}'
    module = __import__(cfg[a.track]['runner'])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    module.run(out,seed,a.phase,'cuda' if cfg[a.track].get('gpu',True) else 'cpu',False)
