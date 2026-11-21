"""Execute byte-identical archive scripts; compare fresh JSON to preserved inputs."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
JOBS = [
    ('alignment_global_boundary/verify_objective_comparison.py', 'objective_comparison_results.json'),
    ('interaction_label_efficiency/finite_sample_check.py', 'results.json'),
    ('robust_moment_recovery/compare_estimators.py', 'comparison_results.json'),
    ('robust_moment_recovery/robust_stress_test.py', 'robust_stress_results.json'),
    ('interaction_diagnostics/check_diagnostics.py', 'results.json'),
    ('sparse_interaction_access/verify_sparse_interactions.py', 'results.json'),
    ('higher_order_interactions/moment_check.py', 'moment_check_results.json'),
    ('structural_mode_selection/verify_gaussian_flow.py', None),
]

def compare(a, b, path='', differences=None):
    differences = [] if differences is None else differences
    if path == '/environment':
        return differences
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                differences.append(dict(path=path+'/'+k, issue='missing key'))
            else: compare(a[k], b[k], path+'/'+k, differences)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): differences.append(dict(path=path, issue='length'))
        else:
            for i, (x,y) in enumerate(zip(a,b)): compare(x,y,path+'/'+str(i),differences)
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)):
        delta=abs(a-b)
        if delta > 1e-8 + 1e-6*abs(a):
            differences.append(dict(path=path, archived=a, rerun=b, absolute_difference=delta))
    elif a != b:
        differences.append(dict(path=path, archived=a, rerun=b))
    return differences

def run(job):
    name, output=job
    archived=ROOT/'reproduction/archive/analysis'/name
    script=ROOT/'reproduction/rerun/analysis'/name
    assert archived.read_bytes()==script.read_bytes()
    destination=script.with_name(output) if output else None
    if destination is not None and destination.exists(): destination.unlink()
    log=ROOT/'reproduction/logs'/name.replace('/','__')
    log=log.with_suffix('.log');log.parent.mkdir(exist_ok=True)
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'MKL_NUM_THREADS':'1','MPLCONFIGDIR':'/tmp/accessibility-mpl','PYTHONDONTWRITEBYTECODE':'1'}
    started=time.monotonic()
    with log.open('w') as f:
        p=subprocess.run([sys.executable,str(script)],cwd=ROOT/'reproduction/rerun',env=env,stdout=f,stderr=subprocess.STDOUT)
    differences=[]
    if p.returncode==0 and destination is not None:
        differences=compare(json.loads(archived.with_name(output).read_text()),json.loads(destination.read_text()))
    row=dict(script=name,returncode=p.returncode,seconds=time.monotonic()-started,
             source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
             differences=differences,comparison='numeric atol=1e-8, rtol=1e-6; environment excluded' if output else 'stdout-only original check',
             log=str(log.relative_to(ROOT)))
    print(json.dumps({k:v for k,v in row.items() if k!='differences'}),flush=True)
    return row

if __name__=='__main__':
    shutil.copytree(ROOT/'reproduction/archive',ROOT/'reproduction/rerun',dirs_exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(run,JOBS))
    report=dict(kind='constructed representations only',runs=rows,
                all_executed=all(r['returncode']==0 for r in rows),
                all_comparisons_within_tolerance=all(not r['differences'] for r in rows),
                all_numerical_comparisons_within_tolerance=all(
                    r['returncode']==0 and all(d['path']=='/numpy_version' for d in r['differences']) for r in rows),
                pdf_builder='Not run: ReportLab is absent; supplied PDF preserved. Numerical scripts do not require it.')
    (ROOT/'reproduction/comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['all_executed']: sys.exit(1)
