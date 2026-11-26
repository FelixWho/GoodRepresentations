"""Full weight curves, independent signal checks, and paired seed comparisons."""
import argparse
from pathlib import Path
import sys
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import read_json,save,interval,sha, protocol_path
from src.weight_sweep import eligible


def fmt(values):
    if not values:return 'missing'
    a=interval(values)
    if a['n']<2:return f"{a['mean']:.4g} (n=1; CI unavailable)"
    return f"{a['mean']:.4g} [{a['ci95'][0]:.4g}, {a['ci95'][1]:.4g}], n={a['n']}"


def row(*cells):
    return '| ' + ' | '.join(map(str,cells)) + ' |'


def collect(root):
    rows=[];failures=[]
    for f in sorted((root/'evaluate').glob('*/seed_*/*/*/sweep_case.json')):
        case=f.parent;metadata=read_json(f);record=read_json(case/'complete.json')
        diag=read_json(case/'representation_diagnostics.json');train=Path(metadata['training'])
        test=read_json(train/'test.json')
        observed=np.array(record['observed'],bool);bi=record['config']['budgets'].index(128)
        values=np.load(case/'readouts.npz');pre=root/'prepare'/metadata['world']/f"seed_{metadata['seed']:02d}"
        gradient=read_json(pre/'gradient_ratios.json')
        for head in ['shared_moments','shared_prediction','fixed_tanh10','fixed_tanh_compressed10']:
            if head not in values.files:continue
            risk=values[head]
            rows.append(dict(metadata,head=head,axis_error=diag['axis_mse'],linear_factor_error=diag['linear_factor_mse'],
                nonlinear_factor_error=diag['nonlinear_factor_probe_mse'],pair_product_error=diag['pair_product_mse'],
                observed_mse=float(risk[bi,:,:,0][:,observed].mean()),unseen_mse=float(risk[bi,:,:,0][:,~observed].mean()),
                unseen_approximation_mse=float(risk[-1,:,:,0][:,~observed].mean()),
                gradient_ratio=metadata['weight']*gradient['median_ratio'][metadata['method']] if metadata['method']!='baseline' else 0.,
                identifying_signal=float(test['signal']['spectrum'][-1]),noise_adjusted_signal=test['signal_screen']['reproducible_strength'],
                point_guard_pass=test['point_guard_pass'],signal_valid=test['signal_valid'],
                alignment=test['population']['alignment_mse'],gaussian_cf=float(np.mean([v['gaussian_cf_unbiased'] for v in test['population']['views']])),
                covariance_error=float(np.mean([v['covariance_rmse'] for v in test['population']['views']])),
                observation_reconstruction_mse=test['observation_reconstruction_mse'],path=str(case)))
    for f in root.glob('train/*/seed_*/*/failure.json'):failures.append(dict(path=str(f),**read_json(f)))
    for f in root.glob('evaluate/*/seed_*/*/failure.json'):failures.append(dict(path=str(f),**read_json(f)))
    return rows,failures


def aggregate(rows):
    result=defaultdict(list)
    for r in rows:result[(r['world'],r['method'],r['weight'],r['postprocessing'],r['head'])].append(r)
    return result


def paired(left,right,key):
    a={r['seed']:r[key] for r in left};b={r['seed']:r[key] for r in right}
    return [a[s]-b[s] for s in sorted(a.keys()&b.keys())]


def report(root):
    sweep=read_json(root/'config.json')
    if not (root/'selection.json').exists():
        (root/'DISENTANGLEMENT_WEIGHT_SWEEP_RESULTS.md').write_text('# Weight sweep incomplete\n\nThe pipeline stopped before unlabeled selection was frozen. Inspect the preparation, planning and training logs; no completed sweep or confirmation is claimed.\n')
        return
    selection=read_json(root/'selection.json')
    rows,failures=collect(root);groups=aggregate(rows)
    save(root/'summary.json',dict(rows=rows,failures=failures,selection=selection))
    lines=['# Disentanglement regularization strength sweep','',
        f"Matched exploratory seeds: {sweep['seeds']}. Targets and factor labels were used only after the unlabeled selection file was frozen. D is the differentiable local-Jacobian extension, not official frozen DSReg. E retains its spectrum floor and additionally faces an independent permutation-noise signal screen.", '',
        f'[Frozen protocol]({protocol_path(root/"source", "DISENTANGLEMENT_WEIGHT_SWEEP_PROTOCOL.md").relative_to(root)}) · [raw numerical results](summary.json) · [unlabeled selection](selection.json).', '',
        'Primary MSE uses 128 training + 128 validation labels. Tasks and noise are averaged within seed; intervals are 95% Student-t across seeds. The separate approximation diagnostic uses 16,384 noiseless labels. Full budgets and assumptions are in the protocol.', '',
        '## Exact weights and gradient ratios','',
        f"Raw grid: {sweep['weights']}. Extra weights use only common-checkpoint gradients. Ratios use the median of {sweep['gradient_batches']} matched batches; they describe the starting checkpoint.", '',
        '| World / method | Exact positive weights | Common-checkpoint unit-weight gradient ratios by seed |','|---|---|---|']
    for world in sweep['worlds']:
        plan=read_json(root/'plans'/(world+'.json'))
        for m in ['D','E']:
            ratios=[read_json(root/'prepare'/world/f'seed_{s:02d}'/'gradient_ratios.json')['median_ratio'][m] for s in sweep['seeds']]
            lines.append(row(f'{world}/{m}', plan[m]['weights'], ratios))
    lines+=['','## Weight curves','',
        'Raw joint embeddings are solid and optionally aligned embeddings dashed. Zero weight and the two ordinary-JEPA post-hoc baselines are included. The weight axis uses a symmetric-log scale solely to include zero. Signal curves describe the encoder before post-hoc rotation; zero on the noise-adjusted signal plot is the independent-noise screening boundary.', '',
        '![Factor axis error](WEIGHT_FACTOR_ERROR.png)','', '![Unseen interaction prediction](WEIGHT_INTERACTION_ERROR.png)','', '![Independent identifying signal](WEIGHT_SIGNAL_STRENGTH.png)','',
        '## All weights and requested metrics','',
        'Endpoint moments are the primary interaction head, matching the historical0.0096/0.785/0.254 comparison. Neural shared heads and fixed-feature comparisons follow below. The nonlinear extraction probe is a fixed256-tanh probe, not an information-theoretic test. Controls and historical encoders use auxiliary head observations; only the original world learns from interactions in its pretraining inputs.', '',
        '| World / method / λ / post-processing | Gradient ratio | Factor axis MSE | Linear factor MSE | Nonlinear factor MSE | Pair-product MSE | Observed interaction MSE | Unseen interaction MSE |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,rs in sorted(groups.items()):
        if key[-1]!='shared_moments':continue
        columns=['gradient_ratio','axis_error','linear_factor_error','nonlinear_factor_error','pair_product_error','observed_mse','unseen_mse']
        lines.append(row(' / '.join(map(str,key[:-1])), *[fmt([r[c] for r in rs]) for c in columns]))
    lines+=['','## Independent signal preservation and JEPA quality','',
        'The prior three historical E runs passed the old point-estimate floor; the handoff assertion that those checks failed does not match these saved artifacts. This sweep preserves that criterion and adds a stricter noise screen. Passing the old floor alone is insufficient for a valid E result. Failure of the conservative new screen can mean weak or statistically unresolved signal, not proven population annihilation.', '',
        '| World / method / λ | Smallest signal singular value | Noise-adjusted reproducible signal | Old floor passes | New validity passes | JEPA alignment | Gaussian CF discrepancy | Covariance error | Observation extraction MSE |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,rs in sorted(groups.items()):
        if key[-1]!='shared_moments' or key[3]!='raw':continue
        signal = [fmt([r[c] for r in rs]) for c in ['identifying_signal','noise_adjusted_signal']]
        passes = [f"{sum(r[c] for r in rs)}/{len(rs)}" for c in ['point_guard_pass','signal_valid']]
        quality = [fmt([r[c] for r in rs]) for c in ['alignment','gaussian_cf','covariance_error','observation_reconstruction_mse']]
        lines.append(row(' / '.join(map(str,key[:3])), *signal, *passes, *quality))
    lines+=['','## Paired comparisons with post-hoc recovery','',
        '| Joint condition | Axis error minus matching post-hoc baseline | Unseen MSE minus matching post-hoc baseline |','|---|---:|---:|']
    for key,rs in sorted(groups.items()):
        world,method,weight,post,head=key
        if method=='baseline' or head!='shared_moments':continue
        baseline=groups.get((world,'baseline',0.,'dsreg' if method=='D' else 'higher',head),[])
        lines.append(row(f'{world}/{method}/{weight:g}/{post}',
                         fmt(paired(rs,baseline,'axis_error')), fmt(paired(rs,baseline,'unseen_mse'))))
    lines+=['','## Shared neural head and fixed-feature checks','',
        '| World / method / λ / post-processing / head | Unseen MSE at128+128 labels | Unseen MSE at16,384 noiseless labels |','|---|---:|---:|']
    for key,rs in sorted(groups.items()):
        if key[-1]=='shared_moments':continue
        lines.append(row(' / '.join(map(str,key)), fmt([r['unseen_mse'] for r in rs]),
                         fmt([r['unseen_approximation_mse'] for r in rs])))
    decisions=[];lines+=['','## Was insufficient regularization strength the problem?','',
        'Weights below were locked using only unlabeled validation. A meaningful smoke improvement requires at least20% lower mean factor-axis error and0.05 lower mean unseen MSE than the matching post-hoc baseline, with both paired changes negative in every seed. Independent marginal/information-proxy gates must still pass; E also needs the independent test signal checks. These are screening thresholds, not significance tests.', '']
    for world in sweep['worlds']:
        for method in ['D','E']:
            weight=selection['selected'][world][method]
            if weight is None:
                reasons=Counter(reason for record in selection['records'][world][method] for check in record['seeds'] for reason in check['reasons'])
                lines.append(f'- {world}/{method}: no weight passed all prespecified unlabeled selection gates. Rejections across weight/seed cases: {dict(reasons)}. Do not call lower training loss successful disentanglement.')
                decisions.append(dict(world=world,method=method,weight=None,confirm=False,reason='no_unlabeled_eligible_candidate'));continue
            rs=groups.get((world,method,weight,'raw','shared_moments'),[])
            baseline=groups.get((world,'baseline',0.,'dsreg' if method=='D' else 'higher','shared_moments'),[])
            axis=paired(rs,baseline,'axis_error');risk=paired(rs,baseline,'unseen_mse')
            reference=np.mean([r['axis_error'] for r in baseline]) if baseline else 0.
            independent=[eligible(read_json(Path(r['training'])/'test.json'),read_json(root/'train'/world/f"seed_{r['seed']:02d}"/'baseline/test.json'),method,sweep)['eligible'] for r in rs]
            improvement=(len(axis)==len(sweep['seeds']) and len(rs)==len(sweep['seeds']) and all(independent)
                and all(a<0 for a in axis) and all(a<0 for a in risk) and np.mean(axis)<=-.2*reference and np.mean(risk)<=-.05)
            confirm=bool(improvement and world in ['historical','original'])
            decisions.append(dict(world=world,method=method,weight=weight,confirm=confirm,screen_improved=bool(improvement),paired_axis=axis,paired_unseen=risk,independent_validity=independent))
            lines.append(f"- {world}/{method}, unlabeled-selected λ={weight:g}: paired axis change {fmt(axis)}; paired unseen-risk change {fmt(risk)}; independent validity {sum(independent)}/{len(independent)}. {'Meets the prespecified screen for fresh-seed confirmation.' if confirm else 'Does not justify a positive confirmatory claim from this screen.'}")
    lines+=['','A benefit at stronger weight supports insufficient strength only for the specified world and readout. No benefit across the grid does not establish universal ineffectiveness. Use gradient ratios to distinguish weak pressure; signal and marginal checks to identify invalid solutions; and affine/nonlinear extraction plus interaction errors to separate factor separation from downstream usefulness. Sparse/dense controls diagnose assumption mismatch. Lower nonlinear-probe performance is not proof of irreversible information loss.','',
        '## Failures and completeness','']
    for world in sweep['worlds']:
        for seed in sweep['seeds']:
            for stage,file in [('train','train_complete.json'),('evaluate','complete.json')]:
                path=root/stage/world/f'seed_{seed:02d}'/file
                state=read_json(path) if path.exists() else {'complete':False,'failures':['missing completion marker']}
                lines.append(f"- {world}, seed{seed}, {stage}: complete={state['complete']}; failures={state.get('failures',[])}")
    lines+=['','All checkpoints, configurations, raw per-seed arrays, unsuccessful cases and source hashes are preserved under this run directory. No confirmatory seeds are represented by these smoke results.']
    save(root/'confirmation_candidates.json',dict(candidates=decisions,selection_sha256=sha(root/'selection.json'),fresh_seed_count=20,submitted=False))
    plot(root,groups,sweep)
    if (root/'setup_complete.json').exists():lines.insert(2,'**Execution check only: two updates and reduced sample sizes. These are not research results.**\n')
    (root/'DISENTANGLEMENT_WEIGHT_SWEEP_RESULTS.md').write_text('\n'.join(lines)+'\n')
    conclusion=['# Weight sweep smoke status','']
    conclusion += [f"- {d['world']}/{d['method']}: selected weight={d['weight']}; eligible for confirmation={d['confirm']}." for d in decisions]
    conclusion+=['',f'Failed cases: {len(failures)}. Review the detailed report and paired intervals before interpreting the screen.']
    (root/'SMOKE_STATUS.md').write_text('\n'.join(conclusion)+'\n')


def plot(root,groups,sweep):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric,file,label in [('axis_error','WEIGHT_FACTOR_ERROR.png','Factor axis MSE'),('unseen_mse','WEIGHT_INTERACTION_ERROR.png','Unseen interaction MSE'),('noise_adjusted_signal','WEIGHT_SIGNAL_STRENGTH.png','Smallest signal minus permutation noise')]:
        fig,axes=plt.subplots(2,2,figsize=(12,8),squeeze=False)
        for ax,world in zip(axes.ravel(),sweep['worlds']):
            for method,color in [('D','tab:blue'),('E','tab:orange')]:
                for post,style in [('raw','-'),('dsreg' if method=='D' else 'higher','--')]:
                    if metric=='noise_adjusted_signal' and post!='raw':continue
                    zero=groups.get((world,'baseline',0.,post,'shared_moments'),[])
                    points=sorted([(key[2],rs) for key,rs in groups.items() if key[0]==world and key[1]==method and key[3]==post and key[4]=='shared_moments'])
                    if zero:points=[(0.,zero)]+points
                    if not points:continue
                    xs=[w for w,_ in points];ys=[np.mean([r[metric] for r in rs]) for _,rs in points]
                    error=[interval([r[metric] for r in rs])['ci95'][1]-np.mean([r[metric] for r in rs]) for _,rs in points]
                    ax.errorbar(xs,ys,yerr=error,color=color,linestyle=style,marker='o',label=method+'/'+post,capsize=2)
            for post,color in [('dsreg','tab:green'),('higher','tab:red')]:
                rs=groups.get((world,'baseline',0.,post,'shared_moments'),[])
                if rs:ax.axhline(np.mean([r[metric] for r in rs]),color=color,linestyle=':',label='JEPA + '+post)
            if metric=='noise_adjusted_signal':ax.axhline(0,color='black',linewidth=.7)
            ax.set_xscale('symlog',linthresh=.005);ax.set_xlim(left=0);ax.set_xlabel('Regularization weight λ (zero included)');ax.set_ylabel(label);ax.set_title(world);ax.legend(fontsize=7)
        for ax in axes.ravel()[len(sweep['worlds']):]:ax.set_visible(False)
        fig.tight_layout();fig.savefig(root/file,dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);a=p.parse_args();report(a.input)
