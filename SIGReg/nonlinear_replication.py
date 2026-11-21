"""Five fresh primary-comparison seed pairs, after the initial three-seed study."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from nonlinear_campaign import execute
from nonlinear_images import ImageConfig, source_provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('SIGReg/results/nonlinear_images_20261101'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--plan-only',action='store_true')
    a=p.parse_args()
    selected=[dict(name=f'{method}_seed{seed}',seed=seed,method=method,
                   config=asdict(ImageConfig(steps=12000)),warmstart=None)
              for seed in range(4,9) for method in ['random','reference']]
    hashes=source_provenance(a.output)
    plan=dict(jobs=selected,source_hashes=hashes,
              runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              reason='Improve precision after seeing the initial three pairs; fixed five fresh seeds, no hyperparameter changes or exclusions.')
    path=a.output/'replication_plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:
        raise RuntimeError('Refusing to replace a changed replication plan')
    path.write_text(json.dumps(plan,indent=2)+'\n')
    if a.plan_only:
        print('Saved replication plan for ten runs; no training started.')
        return
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(execute,job,a.output,hashes) for job in selected]
        for future in as_completed(futures):
            print(json.dumps(future.result()),flush=True)


if __name__=='__main__':
    main()
