"""Run the archived Gaussian flow through the learned-code evaluation functions."""
import argparse
import importlib.util
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import ROOT,save,sha
from src.data import World
from src.moments import phi2
from src.probes import fit_ridge
from src.objectives import population_metrics

def main(output):
    source=ROOT/'reproduction/archive/analysis/alignment_global_boundary/verify_objective_comparison.py'
    spec=importlib.util.spec_from_file_location('archived_flow',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for rep in range(5):
        w=World(dict(name='analytic_evaluator',rho=[.9,.1],observation='gaussian'))
        z=[w.evaluation_pairs(n,split,rep)[1] for n,split in [(8192,'fit'),(4096,'val'),(32768,'test')]]
        for time in [0.,.1,.2]:
            u=[np.stack([module.flow(a,time) for a in block]) for block in z]
            errors=[]
            for view in range(2):
                (c,b),_=fit_ridge(u[0][view],z[0][view],u[1][view],z[1][view])
                primitive=float(np.mean((u[2][view]@c+b-z[2][view])**2))
                f=[phi2(a[view]) for a in u];truth=[a[view,:,0]*a[view,:,1] for a in z]
                (c,b),_=fit_ridge(f[0],truth[0],f[1],truth[1])
                errors.append(dict(primitive_linear_mse=primitive,product_quadratic_mse=float(np.mean((f[2]@c+b-truth[2])**2))))
            rows.append(dict(rep=rep,time=time,metrics=population_metrics(u[2],seed=301+rep),accessibility=errors))
    save(output,dict(kind='untrained Gaussian-preserving flow; same evaluator as learned encoders',source_sha256=sha(source),
                     integration='RK4 max step .001; numerical approximation of exact measure-preserving flow',rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
