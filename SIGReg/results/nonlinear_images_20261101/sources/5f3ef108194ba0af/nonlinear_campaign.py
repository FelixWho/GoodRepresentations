"""Run the fixed nonlinear-image plan, preserving all completed evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'

import torch
from nonlinear_images import ImageConfig, run, source_provenance


def jobs():
    result=[]
    for seed in [1,2,3]:
        result.append(dict(name=f'supervised_seed{seed}',seed=seed,method='supervised',
                           config=asdict(ImageConfig(steps=3000)),warmstart=None))
    for group, method, change in [
        ('random','random',{}), ('reference','reference',{}),
        ('strong_weight','random',dict(lam=.6)),
        ('equal_correlations','random',dict(rho_weak=.6)),
        ('swapped_layout','random',dict(swap_layout=True)),
        ('warm_random','random',{}), ('warm_reference','reference',{}),
    ]:
        for seed in [1,2,3]:
            result.append(dict(name=f'{group}_seed{seed}',seed=seed,method=method,
                               config=asdict(replace(ImageConfig(steps=12000),**change)),
                               warmstart=f'supervised_seed{seed}/final.pt' if group.startswith('warm_') else None))
    return result


def execute(job, output, expected_hashes):
    output=Path(output)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    target=output/job['name']
    if source_provenance(output)!=expected_hashes:
        raise RuntimeError('Source changed after plan was saved')
    path=target/'result.json'
    if path.exists():
        result=json.loads(path.read_text())
        if (result['source_hashes']!=expected_hashes or result['config']!=job['config']
            or result['seed']!=job['seed'] or result['method']!=job['method']):
            raise RuntimeError(f'Incompatible existing result {path}')
    else:
        target.mkdir(parents=True,exist_ok=True)
        warm=output/job['warmstart'] if job['warmstart'] else None
        with (target/'training.log').open('w') as stream,contextlib.redirect_stdout(stream):
            result=run(ImageConfig(**job['config']),job['method'],job['seed'],output,job['name'],
                       warmstart=warm,include_mlp=True)
    probes=result['probes']
    ridge=probes['ridge']['shared']['whitened']['2048']['test']
    view=probes['ridge']['view']['whitened']['2048']['test']
    return dict(name=job['name'],seconds=result['training_seconds'],
                shared_mse_strong=ridge['mse_strong'],shared_mse_weak=ridge['mse_weak'],
                view_mse_strong=view['mse_strong'],view_mse_weak=view['mse_weak'],
                participation_ratio=result['geometry']['participation_ratio'],
                objective=result['geometry']['random_objective_at_lambda_005'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('SIGReg/results/nonlinear_images_20261101'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--groups',nargs='+')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    selected=jobs()
    if a.groups:
        selected=[j for j in selected if j['name'].rsplit('_seed',1)[0] in a.groups]
    hashes=source_provenance(a.output)
    plan=dict(jobs=jobs(),source_hashes=hashes,mlp_probes=True,
              analysis='All seeds retained; test data do not select configurations.')
    plan_path=a.output/'confirmatory_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
        raise RuntimeError('Refusing to replace an incompatible confirmatory plan')
    plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    start=time.monotonic()
    completed=[]
    for phase in [True,False]:
        phase_jobs=[j for j in selected if (j['method']=='supervised')==phase]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(execute,j,a.output,hashes) for j in phase_jobs]
            for future in as_completed(futures):
                result=future.result()
                completed.append(result)
                print(json.dumps(result),flush=True)
                (a.output/'last_execution.json').write_text(json.dumps(dict(
                    elapsed_seconds=time.monotonic()-start,completed=completed),indent=2)+'\n')


if __name__=='__main__':
    main()
