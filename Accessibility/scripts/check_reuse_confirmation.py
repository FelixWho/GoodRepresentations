"""Gate confirmation on execution and pairing contracts, never favorable risk values."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import read_json, save, sha


def check(root, cfg, phase='smoke', allow_quick=False):
    records = []
    for seed in cfg[phase+'_seeds']:
        bases = {stage:root/phase/stage/f'seed_{seed}' for stage in ['oracle','diagnostics','theory']}
        for stage,base in bases.items():
            assert read_json(base/'complete.json')['complete'], str(base)
            assert allow_quick or not read_json(base/'manifest.json')['quick'], 'Reduced-budget check cannot authorize confirmation'
        for condition in ['shared','unrelated']:
            assert read_json(bases['oracle']/condition/'world.json')==read_json(bases['diagnostics']/condition/'world.json')
            assert read_json(bases['oracle']/condition/'inputs.json')==read_json(bases['diagnostics']/condition/'inputs.json')
        for stage,base in bases.items():
            for case in sorted(base.glob('*/*/case.json')):
                path = case.parent
                result = read_json(path/'complete.json')
                frozen = read_json(path/'frozen.json')
                condition = case.parent.parent.name
                reference = bases['oracle']/('unrelated' if condition=='unrelated' else 'shared')/'oracle'
                target = read_json(reference/'complete.json')
                # Collapse is a scientific outcome, including in negative controls.
                assert all(message=='Collapsed exposed features; no reader fitted'
                           for message in result['failures'].values()), (path,result['failures'])
                assert not frozen['targets_used'] and not frozen['graph_supplied']
                assert result['target_hashes']==target['target_hashes'], str(path)
                assert result['noise_hashes']==target['noise_hashes'], str(path)
                assert sha(path/'readouts.npz')==result['results_sha256']
                assert sha(path/'frozen.json')==result['frozen_sha256']
                for name,info in result['methods'].items():
                    assert info['width']==10 or name=='full_dictionary', (path,name)
                candidates = cfg['fixed_candidates']
                selected = min(candidates,key=lambda name:(result['methods'][name]['observation_validation_mse'],name))
                assert result['methods']['fixed_selected10']['selected']==selected
                with np.load(path/'readouts.npz') as arrays:
                    assert set(arrays.files)==set(result['methods'])-set(result['failures'])
                    assert all(np.isfinite(a).all() for a in arrays.values())
                records.append(str(path.relative_to(root)))
        assert len(list(bases['oracle'].glob('*/*/case.json')))==2
        assert len(list(bases['diagnostics'].glob('*/*/case.json')))==20
        assert len(list(bases['theory'].glob('*/*/case.json')))==len(cfg['theory_conditions'])
    save(root/phase/'implementation_check.json',dict(passed=True, cases=records,
         downstream_performance_used=False, quick_allowed=allow_quick))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    a = p.parse_args()
    check(a.input,read_json(a.input/'config.json'))
