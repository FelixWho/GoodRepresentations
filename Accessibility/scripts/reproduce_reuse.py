"""Reproduce the supplied population pilot, then add matched finite-label probes."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import ROOT,save,sha
from src.reusable import rng,downstream,compress


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output/'reference';out.mkdir(parents=True,exist_ok=False)
    for source in (ROOT/'vendor/reuse_reference').glob('*.py'):shutil.copy2(source,out/source.name)
    for name in ['check_theory.py','check_recovery_compatibility.py','verify_controls.py','check_reuse.py']:
        with (out/(name+'.log')).open('w') as log:
            subprocess.run([sys.executable,str(out/name)],check=True,stdout=log,stderr=subprocess.STDOUT)
    expected=json.loads((ROOT/'resources/reuse_reference_expected.json').read_text())
    actual=json.loads((out/'results.json').read_text())
    for key,entry in expected['summary'].items():
        for metric,value in entry.items():np.testing.assert_allclose(actual['summary'][key][metric],value,rtol=1e-7,atol=1e-9)
    save(out/'reproduction.json',dict(passed=True,expected_sha256=sha(ROOT/'resources/reuse_reference_expected.json'),
        population_summary=actual['summary'],scope='Unchanged 12-seed supplied oracle mechanism test'))
    spec=importlib.util.spec_from_file_location('reference',out/'check_reuse.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    cfg=json.loads((ROOT/'configs/reusable_interactions.json').read_text())
    # Only three finite-label pilot seeds; the unchanged reproduction above uses all twelve.
    for seed in range(cfg['seed_count']):
        world=np.random.default_rng(11000+seed);w=ref.unit_rows(world.normal(size=(5,8)))
        alt=world.normal(size=(5,8));alt-=np.einsum('ij,ij->i',alt,w)[:,None]*w;alt=ref.unit_rows(alt)
        additive=world.normal(size=(5,12))/np.sqrt(5);mixing=ref.unit_rows(world.normal(size=(5,12)))
        sample=np.random.default_rng(21000+seed);u=sample.normal(size=(ref.N,5));b=ref.dictionary(u);q=np.einsum('ndr,dr->nd',b,w)
        obs=u@additive+np.stack([q[:,i]*q[:,j] for i,j in sorted(ref.EDGES)],1)@mixing+sample.normal(scale=.5,size=(ref.N,12))
        heads=np.load(out/'heads'/f'seed_{seed:02d}.npz')
        def full(x):
            v=ref.dictionary(x)
            return np.concatenate([(v[:,i,:,None]*v[:,j,None,:]).reshape(len(x),64) for i,j in ref.ALL_PAIRS],1)
        projection,info=compress(full(u),np.column_stack((u,b.reshape(len(u),-1))),obs,10,cfg['covariance_cutoff'])
        dest=out/f'finite_{seed:02d}';dest.mkdir()
        np.savez_compressed(dest/'frozen.npz',projection=projection,**dict(heads))
        save(dest/'frozen.json',dict(sha256=sha(dest/'frozen.npz'),targets_used=False,compression=info))
        methods={}
        for name in ['learned','random_fixed','null','missing']:
            def f(x,v=heads[name]):
                q=np.einsum('ndr,dr->nd',ref.dictionary(x),v)
                return np.column_stack([q[:,i]*q[:,j] for i,j in ref.ALL_PAIRS])
            methods[name]=f
        methods['fixed_dictionary_compressed10']=lambda x:full(x)@projection
        methods['full_dictionary640']=full
        sizes=dict(reference=cfg['reference_n'],label_train=cfg['approximation_n'],label_validation=cfg['approximation_n'],test=cfg['test_n'])
        data={k:rng(seed,'reference_probe_'+k).normal(size=(n,5)) for k,n in sizes.items()}
        y={}
        for k in ['label_train','label_validation','test']:
            q=np.einsum('ndr,dr->nd',ref.dictionary(data[k]),w)
            y[k]=np.column_stack([q[:,i]*q[:,j] for i,j in ref.ALL_PAIRS])
        noise=[[rng(seed,f'reference_noise_{rep}_{part}').normal(scale=np.sqrt(cfg['label_noise_variance']),size=y['label_train'].shape) for part in range(2)] for rep in range(cfg['noise_repetitions'])]
        values={};geometry={}
        for name,f in methods.items():values[name],geometry[name]=downstream(f,data,y,cfg,noise)
        np.savez_compressed(dest/'readouts.npz',**values)
        save(dest/'complete.json',dict(seed=seed,config=cfg,observed=[p in ref.EDGES for p in ref.ALL_PAIRS],geometry=geometry,results_sha256=sha(dest/'readouts.npz')))
    save(out/'complete.json',dict(population_reproduced=True,finite_label_seeds=cfg['seed_count']))


if __name__=='__main__':main()
