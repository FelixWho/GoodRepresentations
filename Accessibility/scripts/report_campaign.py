"""Concise five-part report, including incomplete runs and paired seed uncertainty."""
import argparse
import json
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import save,interval, protocol_path

TITLES={
 'JOINT_DISENTANGLEMENT_RESULTS':'Joint disentanglement',
 'FACTOR_DISTORTION_RESULTS':'Factor distortion',
 'SELF_SUPERVISED_REUSE_RESULTS':'Self-supervised reuse',
 'LEARNED_VS_FIXED_RESULTS':'Learned versus fixed features',
 'OBJECTIVE_ACCESSIBILITY_RESULTS':'Objective and accessibility'}
SCOPES=[['joint'],['distortion'],['oracle','reuse'],['oracle','reuse'],['objectives']]


def gather(root):
    rows=[];status=[]
    for stage in ['oracle','joint','distortion','reuse','objectives']:
        for seed in range(3):
            base=root/stage/f'seed_{seed:02d}';final=base/'complete.json'
            state=json.loads(final.read_text()) if final.exists() else {'complete':False,'failures':['Missing final completion marker; pending, cancelled, failed, or timed out.']}
            status.append(dict(stage=stage,seed=seed,**state))
            for file in sorted(base.rglob('complete.json')):
                result=json.loads(file.read_text())
                if 'methods' not in result:continue
                case=file.parent;diag=case/'representation_diagnostics.json'
                if not diag.exists():continue
                diagnostic=json.loads(diag.read_text());metadata=json.loads((case/'case.json').read_text()) if (case/'case.json').exists() else {}
                observed=np.array(result['observed'],bool);bi=result['config']['budgets'].index(128)
                with np.load(case/'readouts.npz') as arrays:
                    for method,risk in arrays.items():
                        d=result['methods'][method]
                        rows.append(dict(stage=stage,seed=seed,case=str(case.relative_to(base)),method=method,
                            observed=float(risk[bi,:,:,0][:,observed].mean()),unseen=float(risk[bi,:,:,0][:,~observed].mean()),
                            observed_approximation=float(risk[-1,:,:,0][:,observed].mean()),unseen_approximation=float(risk[-1,:,:,0][:,~observed].mean()),
                            axis_mse=diagnostic['axis_mse'],linear_factor_mse=diagnostic['linear_factor_mse'],
                            nonlinear_factor_probe_mse=diagnostic['nonlinear_factor_probe_mse'],pair_product_mse=diagnostic['pair_product_mse'],
                            raw_linear_pair_product_mse=diagnostic['raw_linear_pair_product_mse'],nonlinear_view_prediction_mse=diagnostic.get('nonlinear_view_prediction_mse'),population=diagnostic['population'],
                            width=d['width'],parameters=d.get('parameters',d.get('fitted_projection_parameters',d.get('feature_parameters',0))),
                            feature_parameters=d.get('feature_parameters'),fitting_seconds=d.get('fitting_seconds'),
                            observation_validation_mse=d['observation_validation_mse'],metadata=metadata,path=str(case)))
    return rows,status


def fmt(values):
    if not values:return 'missing'
    s=interval(values)
    if s['n']<2:return f"{s['mean']:.4f} (n=1; CI unavailable)"
    return f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}] (n={s['n']})"


def grouped(rows):
    g=defaultdict(list)
    for r in rows:g[(r['stage'],r['case'],r['method'])].append(r)
    return g


def pairs(rows,left,right):
    a={r['seed']:r for r in rows if (r['stage'],r['case'],r['method'])==left}
    b={r['seed']:r for r in rows if (r['stage'],r['case'],r['method'])==right}
    common=sorted(a.keys()&b.keys())
    return [a[s]['unseen']-b[s]['unseen'] for s in common]


def write_reports(root):
    quick=any(json.loads(f.read_text()).get('quick',False) for f in root.glob('*/seed_*/manifest.json'))
    rows,status=gather(root);save(root/'summary.json',dict(rows=rows,status=status))
    overview=[]
    for (filename,title),scope in zip(TITLES.items(),SCOPES):
        selected=[r for r in rows if r['stage'] in scope];g=grouped(selected)
        states=[s for s in status if s['stage'] in scope];success=all(s['complete'] for s in states)
        lines=[f'# {title}', '',f"Status: {'all requested worker tasks finished' if success else 'incomplete or failed worker tasks; inspect failures below'}. Three-seed exploratory smoke only.",'',
            'Primary metric: unseen-pair MSE, 128 training + 128 validation labels, noise variance0.1. Tasks and noise draws are averaged within seed/world; brackets are seed-level Student-t95% intervals. No confirmatory claims from three seeds. Negative intervals reflect uncertainty in a nonnegative mean.', '',
            f'Raw arrays, checkpoints, per-case failures, marginal diagnostics and fitting histories: [campaign output](.). Machine-readable all-method/all-case results: [summary.json](summary.json). Frozen specification: [protocol]({protocol_path(root/"source", "NEXT_CAMPAIGN_PROTOCOL.md").relative_to(root)}).', '']
        if quick:lines.insert(2,'**Execution check only: two training updates and reduced sample sizes. These are not research results.**\n')
        overview.append(f"- {title}: {'completed' if success else 'incomplete'}; {len(selected)} method/seed records.")
        if filename=='JOINT_DISENTANGLEMENT_RESULTS':
            lines+=['Matched joint **fine-tuning** from historical checkpoints. D is a differentiable local-Jacobian extension, not the pinned frozen DSReg algorithm. E uses the supplied historical cubic anchor; independent signal checks below qualify its result. Old dense observations violate DSReg footprint assumptions. Auxiliary interaction channels still enter after pretraining.','']
        elif filename=='FACTOR_DISTORTION_RESULTS':
            lines+=['Invertible rotations, nonlinear Gaussian-preserving mixing and coordinatewise warps preserve information. Gaussian noise loses information. Probe error alone does not establish information loss. Capacity/sensitivity variants run only at the strongest three distortions.','']
        elif filename in ['SELF_SUPERVISED_REUSE_RESULTS','LEARNED_VS_FIXED_RESULTS']:
            lines+=['Fresh encoders use the exact observations supplied to their heads. No affine latent readout and no hidden edges are present; the additive monotone core and cubic identifiability remain favorable assumptions. Oracle checks are independent of encoder fitting. Joint new-world encoders are deferred until Experiment1 review. The unrelated-edge world intentionally lacks identifiable unseen endpoint functions. Families tanh/erf/rational vary with seed; no family-specific inference with one seed per family.','']
            if filename=='LEARNED_VS_FIXED_RESULTS':lines+=['`shared_moments` learns coefficients in a fixed four-tanh bank. `shared_prediction` learns neural scalar functions. Fixed compact banks fit unlabeled projections; full570 is a larger-capacity reference. Smaller reconstruction loss is not itself reusable-function learning.','']
        else:lines+=['Marginal matching uses unlabeled validation only, with covariance gap≤0.1 and whitened characteristic-function gap≤0.002. These finite diagnostics do not establish equality of laws. Unmatched conditions remain confounded; all candidate objectives/regularization strengths remain in training logs.','']
        lines+=['| Condition / method | Observed MSE | Unseen MSE | Unseen, 16,384 noiseless |','|---|---:|---:|---:|']
        methods=['shared_moments','shared_prediction','fixed_tanh10','fixed_tanh_compressed10']
        if filename=='LEARNED_VS_FIXED_RESULTS':methods=['shared_prediction','shared_moments','fixed_tanh10','fixed_tanh_compressed10','fixed_spline_compressed10','fixed_hermite_compressed10','fixed_random_compressed10','pair_prediction','generic_prediction','full_dictionary']
        for key,rs in sorted(g.items()):
            if key[2] not in methods:continue
            if filename=='FACTOR_DISTORTION_RESULTS' and key[2] not in ['shared_moments','shared_prediction']:continue
            lines.append(f"| {' / '.join(key)} | {fmt([r['observed'] for r in rs])} | {fmt([r['unseen'] for r in rs])} | {fmt([r['unseen_approximation'] for r in rs])} |")
        comparisons=[]
        if filename=='JOINT_DISENTANGLEMENT_RESULTS':
            for head in ['shared_moments','shared_prediction']:
                for left,right in [('D','B'),('E','C'),('D_aligned','B'),('E_aligned','C'),('B','A'),('C','A')]:
                    comparisons.append((('joint','evaluations/'+left,head),('joint','evaluations/'+right,head)))
            lines+=['','Independent held-out E signal-floor checks:']
            for f in sorted((root/'joint').glob('seed_*/E/training.json')):
                a=json.loads(f.read_text());lines.append(f"- {f.parent.parent.name}: calibration guard={a['signal_guard_pass']}; independent test guard={a.get('test_signal_guard_pass')}. Failure blocks expansion of E, even if MSE improves.")
        elif filename=='FACTOR_DISTORTION_RESULTS':
            for key in g:
                if key[1].endswith(('/higher','/dsreg')) and key[2]=='shared_moments':comparisons.append((key,(key[0],key[1].rsplit('/',1)[0]+'/raw',key[2])))
        elif filename=='SELF_SUPERVISED_REUSE_RESULTS':
            for world in ['reusable','unrelated']:
                for head in ['shared_moments','shared_prediction']:
                    for left,right in [('higher','raw'),('higher','pca_all_higher'),('higher','ica_all_higher'),('higher','kernel_1_higher')]:comparisons.append((('reuse',world+'/'+left,head),('reuse',world+'/'+right,head)))
        elif filename=='LEARNED_VS_FIXED_RESULTS':
            for stage,case,_ in list(g):
                if _!='shared_prediction':continue
                for fixed in ['fixed_tanh10','fixed_tanh_compressed10','fixed_spline_compressed10','fixed_hermite_compressed10','fixed_random_compressed10','pair_prediction','generic_prediction','full_dictionary']:
                    comparisons.append(((stage,case,'shared_prediction'),(stage,case,fixed)))
        else:
            lines+=['','Marginal matching status (a failure prohibits objective-specific attribution):']
            for f in sorted((root/'objectives').glob('seed_*/*/matching.json')):
                a=json.loads(f.read_text());lines.append(f"- {f.parent.parent.name}/{f.parent.name}: matched={a['matched']}, normalized worst gap={a['normalized_gap']:.3f}; {', '.join(a['selected'])}.")
            for key in g:
                if key[1].endswith('logdet_raw') and key[2]=='shared_moments':comparisons.append((key,(key[0],key[1].replace('logdet_raw','alignment_raw'),key[2])))
        lines+=['','Paired unseen-risk differences (left minus right; negative favors left):','', '| Comparison | Paired difference |','|---|---:|']
        for left,right in comparisons:lines.append(f"| {' / '.join(left)} − {' / '.join(right)} | {fmt(pairs(selected,left,right))} |")
        lines+=['','Representation diagnostics (fixed nonlinear probe measures extraction, not information):','', '| Condition | Axis MSE | Linear factor MSE | Nonlinear factor probe MSE | Pair-product MSE |', '|---|---:|---:|---:|---:|']
        for key,rs in sorted(g.items()):
            if key[2]!='shared_moments':continue
            lines.append(f"| {key[0]}/{key[1]} | {fmt([r['axis_mse'] for r in rs])} | {fmt([r['linear_factor_mse'] for r in rs])} | {fmt([r['nonlinear_factor_probe_mse'] for r in rs])} | {fmt([r['pair_product_mse'] for r in rs])} |")
        if filename=='OBJECTIVE_ACCESSIBILITY_RESULTS':
            lines+=['','Held-out cross-view and marginal diagnostics:','', '| Condition | Linear predictability score (higher better) | Nonlinear predictor MSE | CF discrepancy | Covariance error |','|---|---:|---:|---:|---:|']
            for key,rs in sorted(g.items()):
                if key[2]!='shared_moments':continue
                lines.append(f"| {key[1]} | {fmt([r['population']['optimal_linear_score'] for r in rs])} | {fmt([r['nonlinear_view_prediction_mse'] for r in rs if r['nonlinear_view_prediction_mse'] is not None])} | {fmt([np.mean([v['gaussian_cf_unbiased'] for v in r['population']['views']]) for r in rs])} | {fmt([np.mean([v['covariance_rmse'] for v in r['population']['views']]) for r in rs])} |")
        if filename=='LEARNED_VS_FIXED_RESULTS':
            lines+=['','Exposed width, parameters and fit cost (means across independent worlds; not equal-FLOP comparisons):','', '| Condition / method | Width | Parameters | Fit seconds |','|---|---:|---:|---:|']
            for key,rs in sorted(g.items()):
                if key[2] not in methods:continue
                costs=[r['fitting_seconds'] for r in rs if r['fitting_seconds'] is not None]
                lines.append(f"| {' / '.join(key)} | {rs[0]['width']} | {np.mean([r['parameters'] for r in rs]):.0f} | {np.mean(costs):.2f} |" if costs else f"| {' / '.join(key)} | {rs[0]['width']} | {np.mean([r['parameters'] for r in rs]):.0f} | no separate fit |")
        lines+=['','Failures and missing tasks:']
        missing=[s for s in states if not s['complete']]
        if not missing:lines.append('- None at worker level. Per-method collapsed-feature failures, ICA convergence, and negative-control outcomes remain in raw case records.')
        for s in missing:lines.append(f"- {s['stage']} seed{s['seed']}: {json.dumps(s.get('failures',[]))}")
        lines+=['','Expansion decision: review controls, all three seed outcomes and paired intervals before choosing a single confirmatory comparison. No larger run has been submitted. Mixed signs, failed oracle/guard controls or marginal confounding support diagnosis, not automatic scaling.']
        (root/(filename+'_APPENDIX.md')).write_text('\n'.join(lines)+'\n')
        concise(root,filename,title,lines,selected,comparisons,success)
    plot_distortions(root,rows)
    (root/'SMOKE_STATUS.md').write_text('# Smoke status\n\n'+'\n'.join(overview)+'\n\nNo confirmatory expansion has been submitted. Inspect the five reports before selecting larger runs.\n')



def concise(root,filename,title,detail,rows,comparisons,success):
    # Keep all cases in the appendix; expose prespecified primary comparisons here.
    g=grouped(rows)
    def include(key):
        stage,case,method=key
        if filename=='JOINT_DISENTANGLEMENT_RESULTS':return method in ['shared_moments','shared_prediction']
        if filename=='FACTOR_DISTORTION_RESULTS':
            return method=='shared_moments' and (case.endswith('/raw') or case.startswith('actual_'))
        if filename=='SELF_SUPERVISED_REUSE_RESULTS':
            return method=='shared_moments' and (stage=='oracle' or case.split('/')[-1] in ['raw','higher','dsreg','pca_all_higher','ica_all_higher','kernel_1_higher'])
        if filename=='LEARNED_VS_FIXED_RESULTS':return (stage=='oracle' or case in ['reusable/higher','unrelated/higher']) and method not in ['raw_pairs10']
        return method=='shared_moments' and case.endswith('_raw')
    boundary=detail.index('| Condition / method | Observed MSE | Unseen MSE | Unseen, 16,384 noiseless |')
    lines=detail[:boundary]+[f'[All cases, paired comparisons, diagnostics, parameter counts and failures]({filename}_APPENDIX.md).','',
        '| Primary condition / method | Observed MSE | Unseen MSE |','|---|---:|---:|']
    for key,rs in sorted(g.items()):
        if include(key):lines.append(f"| {' / '.join(key)} | {fmt([r['observed'] for r in rs])} | {fmt([r['unseen'] for r in rs])} |")
    lines+=['','Selected prespecified paired differences (left minus right; negative favors left):']
    count=0
    for left,right in comparisons:
        if left[2]!='shared_moments' and filename!='LEARNED_VS_FIXED_RESULTS':continue
        if filename=='LEARNED_VS_FIXED_RESULTS' and left[1] not in ['reusable','reusable/higher']:continue
        values=pairs(rows,left,right)
        if not values:continue
        count+=1
        if count>12:break
        same_sign=len(values)==3 and (all(v<0 for v in values) or all(v>0 for v in values))
        lines.append(f"- {' / '.join(left)} minus {' / '.join(right)}: {fmt(values)}; consistent sign across three seeds={same_sign}.")
    if filename=='FACTOR_DISTORTION_RESULTS':lines+=['','![Distortion, primitive extraction and interaction error](FACTOR_DISTORTION.png)']
    lines+=['','Interpretation and next step: '+('All worker tasks completed; review the paired intervals and control checks in the appendix before proposing a larger run.' if success else 'At least one worker did not finish successfully. Missing runs are not counted as successes; inspect the appendix and raw failures before interpreting averages.'),
        'A consistent sign is a screening observation, not statistical confirmation. Oracle failure, held-out signal loss, or unmatched objective marginals blocks the corresponding expansion. No approximately20-seed jobs have been submitted.']
    (root/(filename+'.md')).write_text('\n'.join(lines)+'\n')

def plot_distortions(root,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    kinds=['rotation','nonlinear_mixing','coordinatewise','noise']
    for kind in kinds:
        selected=[r for r in rows if r['stage']=='distortion' and r['method']=='shared_moments' and r['metadata'].get('distortion')==kind and r['case'].endswith('/raw')]
        if not selected:continue
        strengths=sorted({r['metadata']['strength'] for r in selected})
        for axis,xkey in zip(axes,['strength','axis_mse','linear_factor_mse']):
            xs=[];ys=[]
            for s in strengths:
                subset=[r for r in selected if r['metadata']['strength']==s]
                xs.append(s if xkey=='strength' else np.mean([r[xkey] for r in subset]));ys.append(np.mean([r['unseen'] for r in subset]))
            axis.plot(xs,ys,'o-',label=kind);axis.set_xlabel(xkey);axis.set_ylabel('Unseen interaction MSE')
    axes[0].legend();fig.tight_layout();fig.savefig(root/'FACTOR_DISTORTION.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);a=p.parse_args();write_reports(a.input)
