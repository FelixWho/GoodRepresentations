"""Predeclared robust-moment stress tests; no labels used for any selection.

All estimators see exactly the same 10,000 (U,t) pairs per replicate. Median
of means uses 11 blocks per cross-fit evaluation fold, fixed before evaluation.
No learned encoder and no empirical whitening are involved.
"""
from pathlib import Path
import json
import numpy as np
from compare_estimators import (scenario, hermite3_moment,
                                residualize_crossfit, recover_joint, evaluate)


def crossfit_median_of_means(u, residual, blocks=11):
    half=len(u)//2
    estimates=[]
    for fold in [np.arange(half),np.arange(half,len(u))]:
        parts=np.array_split(fold,blocks)
        moments=np.stack([hermite3_moment(u[part],residual[part]) for part in parts])
        estimates.append(np.median(moments,axis=0))
    return np.mean(estimates,axis=0)


def main():
    records=[]
    for noise in ['none','student_t3','rare_spikes','frequent_spikes']:
        for rep in range(12):
            rng=np.random.default_rng(26112179+1000*rep)
            u,t,q,v,pop,lam=scenario(rng,10000,8,'nonpolynomial',3.)
            if noise=='student_t3':t=t+rng.standard_t(3,size=len(t))
            if noise=='rare_spikes':t=t+250*rng.standard_normal(len(t))*(rng.random(len(t))<.0002)
            if noise=='frequent_spikes':t=t+100*rng.standard_normal(len(t))*(rng.random(len(t))<.001)
            residual=residualize_crossfit(u,t,weighted=False)
            estimates={'raw_joint':hermite3_moment(u,t),
                       'residual_joint':hermite3_moment(u,residual),
                       'residual_mom_joint':crossfit_median_of_means(u,residual)}
            for method,tensor in estimates.items():
                basis=recover_joint(tensor,v)
                records.append({'noise':noise,'rep':rep,'method':method,
                                'moment_squared_error':float(np.linalg.norm(tensor-pop)**2),
                                **evaluate(basis,q)})
        print(noise,'complete',flush=True)
    summaries=[]
    for noise in ['none','student_t3','rare_spikes','frequent_spikes']:
        for method in ['raw_joint','residual_joint','residual_mom_joint']:
            subset=[r for r in records if (r['noise'],r['method'])==(noise,method)]
            errors=np.array([r['mean_product_mse'] for r in subset])
            summaries.append({'noise':noise,'method':method,
                              'mean_product_mse':float(errors.mean()),
                              'standard_error':float(errors.std(ddof=1)/np.sqrt(len(errors))),
                              'mean_moment_squared_error':float(np.mean([r['moment_squared_error'] for r in subset]))})
    result={'seed':26112179,'d':8,'n':10000,'replicates':12,'model':'nonpolynomial',
            'gamma':3.,'blocks_per_fold':11,'summaries':summaries,'records':records}
    Path(__file__).with_name('robust_stress_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
