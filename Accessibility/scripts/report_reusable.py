"""Pilot results and paired uncertainty; report incomplete jobs explicitly."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import save,interval,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);a=p.parse_args()
    rows=[];checks=[];failures=[]
    for stage in ['oracle','learned']:
        for path in sorted((a.input/stage).glob('seed_*/*/*/complete.json')):
            r=json.loads(path.read_text());folder=path.parent
            if r.get('failures'):failures.append(dict(path=str(path.relative_to(a.input)),methods=r['failures']))
            assert sha(folder/'readouts.npz')==r['results_sha256']
            frozen=json.loads((folder/'frozen.json').read_text())
            assert sha(folder/'frozen.json')==r['frozen_sha256']
            for name,h in frozen['state_hashes'].items():assert sha(folder/name)==h
            values=np.load(folder/'readouts.npz');observed=np.array(r['observed'])
            for name,v in values.items():
                for j,n in enumerate(r['config']['budgets']):
                    for group,mask in [('observed',observed),('unseen',~observed)]:
                        rows.append(dict(stage=stage,base=folder.parent.name,scenario=folder.name,seed=r['seed'],
                            method=name,budget=n,group=group,mse=float(v[j,:,mask,0].mean()),
                            observation_mse=r['methods'][name]['observation_validation_mse'],
                            interaction_variance=r['interaction_variance'],signal_variance=r['signal_variance']))
            checks.append(dict(path=str(path.relative_to(a.input)),hash=sha(path)))
    summaries=[]
    keys=sorted({tuple(r[k] for k in ['stage','base','scenario','method','budget','group']) for r in rows})
    for key in keys:
        group=[r for r in rows if tuple(r[k] for k in ['stage','base','scenario','method','budget','group'])==key]
        summaries.append(dict(zip(['stage','base','scenario','method','budget','group'],key),
            mse=interval([v['mse'] for v in group]),observation_mse=interval([v['observation_mse'] for v in group])))
    paired=[]
    for base in ['oracle','recovered','raw','perturbed']:
        for first in ['shared_moments','shared_prediction','shared_combined','shared_alignment']:
            for second in ['fixed_tanh10','fixed_tanh_compressed10','fixed_spline_compressed10','fixed_random_compressed10','fixed_hermite_compressed10','generic_prediction','full_dictionary']:
                x={r['seed']:r['mse'] for r in rows if r['base']==base and r['scenario']=='reusable' and r['method']==first and r['budget']==128 and r['group']=='unseen'}
                y={r['seed']:r['mse'] for r in rows if r['base']==base and r['scenario']=='reusable' and r['method']==second and r['budget']==128 and r['group']=='unseen'}
                if x and x.keys()==y.keys():paired.append(dict(base=base,first=first,second=second,difference=interval([x[k]-y[k] for k in sorted(x)])))
    expected={s:3 for s in ['oracle','learned']}
    completed={s:len(list((a.input/s).glob('seed_*/complete.json'))) for s in expected}
    status=dict(expected=expected,completed=completed,reference_complete=(a.input/'reference/complete.json').exists(),
        diagnostics_complete=len(list((a.input/'old_diagnostics').glob('seed_*/complete.json'))),
        failed_candidates=failures,twenty_seed_expansion_run=False,stage_c_run=False)
    diagnostics={};reference={}
    for path in sorted((a.input/'old_diagnostics').glob('seed_*/complete.json')):
        record=json.loads(path.read_text())
        assert sha(path.parent/'readouts.npz')==record['results_sha256']
        for name,value in np.load(path.parent/'readouts.npz').items():
            diagnostics.setdefault(name,[]).append(value[1,:,:10,:2].mean(axis=(0,1)))
    for path in sorted((a.input/'reference').glob('finite_*/complete.json')):
        record=json.loads(path.read_text());mask=~np.array(record['observed'])
        assert sha(path.parent/'readouts.npz')==record['results_sha256']
        for name,value in np.load(path.parent/'readouts.npz').items():
            reference.setdefault(name,[]).append(float(value[1,:,mask,0].mean()))
    diagnostic_summary={k:dict(source=interval(np.array(v)[:,0]),target=interval(np.array(v)[:,1])) for k,v in diagnostics.items()}
    reference_summary={k:interval(v) for k,v in reference.items()}
    save(a.input/'summary.json',dict(status=status,per_seed=rows,summary=summaries,paired=paired,audit=checks,
        old_diagnostics=diagnostic_summary,reference_finite_labels=reference_summary))
    lines=['# Reusable interaction functions: pilot results','',
        'Status: '+json.dumps(status),'',
        'Three-seed exploratory intervals are descriptive. Missing runs are not replaced. '
        'All exposed candidates are fixed before downstream labels; primary finite-label budget is 128 training + 128 validation. '
        'The 16,384-label diagnostic uses noiseless targets and remains constrained to coefficient norm 2.',
        '', '## Reusable observations, 128-label unseen-pair MSE','',
        '| Coordinates | Method | Mean MSE | 95% seed interval | Observation validation MSE |',
        '|---|---|---:|---|---:|']
    for r in summaries:
        if r['scenario']=='reusable' and r['budget']==128 and r['group']=='unseen':
            ci=r['mse']['ci95'];lines.append(f"| {r['base']} | {r['method']} | {r['mse']['mean']:.5f} | [{ci[0]:.5f}, {ci[1]:.5f}] | {r['observation_mse']['mean']:.5f} |")
    if diagnostic_summary:
        lines+=['','## Previous experiment: smooth targets, 128 labels','',
            '| Diagnostic | Source MSE | Target MSE |','|---|---:|---:|']
        for name,r in diagnostic_summary.items():lines.append(f"| {name} | {r['source']['mean']:.5f} | {r['target']['mean']:.5f} |")
    if reference_summary:
        lines+=['','## Supplied Fourier world: finite-label extension','',
            '| Method | Unseen-pair MSE, 128 labels |','|---|---:|']
        for name,r in reference_summary.items():lines.append(f"| {name} | {r['mean']:.5f} |")
    lines+=['','## Interpretation limits','',
        'Observed/unseen groups refer to the five nominal cycle edges and their complement. '
        'No-signal and missing-factor ablations remove additional edges; this does not change target grouping. '
        'Learned-coordinate conditions use auxiliary channels: old JEPA pretraining inputs were not restricted to this edge graph. '
        'Oracle coordinates are an explicit diagnostic and do not select learned-coordinate models. '
        'Fixed-bank compression uses the same observation signal. Wider complete dictionaries are capacity references. '
        'No zero-shot, original-input composition, or JEPA-specific advantage claim follows automatically.',
        '', 'All ablations, label curves, observation errors and paired differences are in summary.json. '
        'Raw per-target/per-noise arrays, checkpoints and normalization are retained under each condition. '
        'The reference/ directory contains the supplied reproduction and finite-label controls; '
        'old_diagnostics/ contains the matched saved-checkpoint scale/selection/allocation diagnostics.']
    (a.input/'REUSABLE_INTERACTIONS_RESULTS.md').write_text('\n'.join(lines)+'\n')
    if summaries:plot(a.input,summaries)
    print(json.dumps(status))


def plot(root,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=['shared_moments','shared_prediction','generic_prediction','fixed_tanh_compressed10','fixed_spline_compressed10','fixed_hermite_compressed10','full_dictionary']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,base in zip(axes,['oracle','recovered']):
        for method in methods:
            rows=sorted([r for r in summary if r['base']==base and r['scenario']=='reusable' and r['group']=='unseen' and r['method']==method and r['budget']<16384],key=lambda r:r['budget'])
            if rows:ax.plot([r['budget'] for r in rows],[r['mse']['mean'] for r in rows],'o-',label=method,markersize=3)
        ax.set(title=base,xlabel='Training labels (+ equal validation)',ylabel='Unseen-pair MSE');ax.set_xscale('log',base=2);ax.grid(alpha=.2)
    axes[1].legend(fontsize=7,bbox_to_anchor=(1,1));fig.tight_layout();fig.savefig(root/'learning_curves.png',dpi=180,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':main()
