"""Paired world-level confirmation, representation diagnosis, and population checks."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import t
from src.common import read_json, save, interval, protocol_path
from report_weight_sweep import fmt, row

TITLES = {'oracle':'REUSABLE_INTERACTIONS_CONFIRMATORY',
          'diagnostics':'JEPA_RECOVERY_DIAGNOSTICS', 'theory':'INTERACTION_IDENTIFIABILITY_VALIDATION'}


def collect(root, phase):
    rows, states = [], []
    cfg = read_json(root/'config.json')
    for stage in TITLES:
        for seed in cfg[phase+'_seeds']:
            base = root/phase/stage/f'seed_{seed}'
            status = read_json(base/'complete.json') if (base/'complete.json').exists() else dict(complete=False)
            worker = dict(stage=stage,seed=seed,method_failures=[],**status)
            states.append(worker)
            for path in sorted(base.glob('*/*/case.json')):
                case = path.parent
                metadata = read_json(path)
                result = read_json(case/'complete.json')
                if result['failures']:
                    worker['method_failures'].append(dict(case=str(case),failures=result['failures']))
                diag = read_json(case/'representation_diagnostics.json')
                observed = np.array(result['observed'],bool)
                geometry = np.load(case/'readout_geometry.npz')
                with np.load(case/'readouts.npz') as arrays:
                    for method,risk in arrays.items():
                        details = result['methods'][method]
                        rows.append(dict(stage=stage,seed=seed,condition=metadata['condition'],family=metadata['family'],
                            representation=case.name,method=method,budgets=result['config']['budgets'],
                            observed=risk[:,:,:,0][:,:,observed].mean((1,2)),
                            unseen=risk[:,:,:,0][:,:,~observed].mean((1,2)),
                            reserved_unseen=risk[:,:,:,0][:,:,metadata['reserved_unseen']].mean((1,2)),
                            axis_mse=diag['axis_mse'],linear_factor_mse=diag['linear_factor_mse'],
                            nonlinear_factor_mse=diag['nonlinear_factor_probe_mse'],pair_mse=diag['pair_product_mse'],
                            supervised_factor_mse=metadata['supervised_factor_mse'],width=details['width'],
                            rank=int(geometry[method+'_rank']),
                            parameters=details.get('parameters',details.get('fitted_projection_parameters',details.get('feature_parameters',0))),
                            fit_seconds=details.get('selection_fit_seconds',details.get('fitting_seconds',0)),
                            selected_fixed=details.get('selected'),path=str(case)))
                geometry.close()
    return rows,states


def delta(rows, left, right, budget=128):
    def values(key):
        return {r['seed']:float(r['unseen'][r['budgets'].index(budget)]) for r in rows
                if (r['stage'],r['condition'],r['representation'],r['method'])==key}
    a,b = values(left),values(right)
    return [a[s]-b[s] for s in sorted(a.keys()&b.keys())]


def confidence(values, level=.975):
    if len(values)<2:
        return [None,None]
    half = t.ppf((1+level)/2,len(values)-1)*np.std(values,ddof=1)/np.sqrt(len(values))
    return [float(np.mean(values)-half),float(np.mean(values)+half)]


def report(root, phase):
    cfg = read_json(root/'config.json')
    rows,states = collect(root,phase)
    out = root/phase
    out.mkdir(exist_ok=True)
    save(out/'summary.json',dict(rows=rows,status=states))
    groups = defaultdict(list)
    for r in rows:
        groups[(r['stage'],r['condition'],r['representation'],r['method'])].append(r)
    complete = all(s['complete'] for s in states)
    quick = any(read_json(p)['quick'] for p in out.glob('*/seed_*/manifest.json'))
    confirm = phase=='confirmation' and complete and not quick
    decisions = {}
    for head in cfg['primary_heads']:
        differences = delta(rows,('oracle','shared','oracle',head),('oracle','shared','oracle',cfg['primary_fixed']))
        ci = confidence(differences)
        decisions[head] = dict(n=len(differences),paired_difference=np.mean(differences) if differences else None,
            simultaneous_ci95=ci,success=bool(confirm and len(differences)==len(cfg['confirmation_seeds'])
                and ci[1]<0 and np.mean(differences)<=-cfg['practical_mse_gain']))
    save(out/'decisions.json',dict(primary=decisions,confirmatory=confirm))
    intro = [f'Status: {phase}; {sum(s["complete"] for s in states)}/{len(states)} worker groups complete.', '',
        'Independent worlds are the statistical units. Primary budgets are training labels **plus an equal validation-label budget**; '
        '128 therefore uses 256 labels in total. Label noise and examples are paired. 16,384 labels is a separate noiseless approximation diagnostic.', '',
        f'[Protocol](../{protocol_path(root/"source", "REUSE_CONFIRMATION_PROTOCOL.md").relative_to(root)}) · [Per-world summary](summary.json). '
        'Raw arrays, checkpoints, frozen selections and failure logs remain in the run directory.', '']
    if quick:
        intro.insert(0,'**Reduced-budget execution check only; not research results.**\n')
    for stage,filename in TITLES.items():
        lines = ['# '+filename.replace('_',' ').title(),'']+intro
        if stage=='oracle':
            lines += ['Primary comparison: each shared head minus the prespecified `fixed_tanh10`, the strongest '
                      'matched-width fixed method in the earlier three worlds. The two 97.5% intervals provide Bonferroni 95% simultaneous coverage. '
                      'Success requires the upper endpoint below zero and mean improvement at least 0.02.', '',
                      '| Shared head | Paired MSE difference | Simultaneous interval | Confirmed success |','|---|---:|---|---|']
            for head,d in decisions.items():
                lines.append(row(head,d['paired_difference'],d['simultaneous_ci95'],d['success']))
            lines += ['', '`shared_moments` learns coefficients in a fixed four-tanh bank; only `shared_prediction` learns neural scalar functions. '
                      '`fixed_selected10` selects among fixed shapes and observation-fitted projections using only observation validation. '
                      'All compact methods expose ten features and share covariance-normalized, norm-at-most-two readouts. '
                      'The full dictionary is a larger-capacity reference. Oracle coordinates are supplied to isolate the mechanism.', '']
        elif stage=='diagnostics':
            lines += ['All conditions use the same original observation worlds and shared heads. Oracle rotation and nonlinear maps use '
                      'factor supervision on disjoint diagnostic splits; they are not deployable unsupervised methods. '
                      'ICA uses both views of the same encoder-training pool. Percentile maps use a separate unlabeled calibration split.', '']
        else:
            lines += ['Shared worlds satisfy the rank-one product-coordinate assumptions. Weak/isolated conditions reduce incident evidence '
                      'for factor zero; strong doubles all coefficients; disconnected is a three-node path plus a separate edge. '
                      'The base oracle runs supply the ordinary-strength comparison. Read the population checks below separately from finite-label errors.', '']
        lines += ['| Condition / representation / head | Observed MSE at 128 | Unseen MSE at 128 | Unseen, 16,384 noiseless |',
                  '|---|---:|---:|---:|']
        for key,rs in sorted(groups.items()):
            if key[0]!=stage or (stage!='oracle' and key[-1] not in cfg['primary_heads']):
                continue
            metric = lambda r,name:float(r[name][r['budgets'].index(128)])
            lines.append(row(' / '.join(key[1:]),fmt([metric(r,'observed') for r in rs]),
                             fmt([metric(r,'unseen') for r in rs]),fmt([float(r['unseen'][-1]) for r in rs])))
        if stage=='oracle':
            lines += ['', '| Function family / shared head | Paired difference vs primary fixed |', '|---|---:|']
            for family in cfg['families']:
                for head in cfg['primary_heads']:
                    subset = [r for r in rows if r['family']==family]
                    lines.append(row(family+'/'+head,fmt(delta(subset,('oracle','shared','oracle',head),('oracle','shared','oracle',cfg['primary_fixed'])))))
            lines += ['', '| Condition / head | Width / mean effective rank | Fitted parameter count | Fit seconds |','|---|---:|---:|---:|']
            for key,rs in sorted(groups.items()):
                if key[0]=='oracle':
                    lines.append(row(key[1]+'/'+key[-1],f"{rs[0]['width']} / {np.mean([r['rank'] for r in rs]):.1f}",np.mean([r['parameters'] for r in rs]),np.mean([r['fit_seconds'] for r in rs])))
        if stage=='theory':
            lines += ['', '| Condition / head | MSE on original five held-out pairs at 128 |','|---|---:|']
            for key,rs in sorted(groups.items()):
                if key[0]=='theory' and key[-1] in cfg['primary_heads']:
                    lines.append(row(key[1]+'/'+key[-1],fmt([r['reserved_unseen'][r['budgets'].index(128)] for r in rs])))
        if stage=='diagnostics':
            lines += ['', '| Condition / representation | Axis MSE | Linear extraction | Fixed nonlinear extraction | Pair-product MSE | Supervised factor MSE |',
                      '|---|---:|---:|---:|---:|---:|']
            for key,rs in sorted(groups.items()):
                if key[0]=='diagnostics' and key[-1]=='shared_moments':
                    lines.append(row(key[1]+'/'+key[2],*[fmt([r[m] for r in rs]) for m in ['axis_mse','linear_factor_mse','nonlinear_factor_mse','pair_mse']],
                                     fmt([r['supervised_factor_mse'] for r in rs if r['supervised_factor_mse'] is not None])))
        if stage!='theory':
            lines += ['', '| Condition / representation / head | Paired difference vs fixed-selected or raw JEPA |','|---|---:|']
            for key in sorted(groups):
                if key[0]!=stage or key[-1] not in cfg['primary_heads']:
                    continue
                comparator = (stage,key[1],key[2],'fixed_selected10') if stage=='oracle' else (stage,key[1],'jepa_raw',key[-1])
                lines.append(row(' / '.join(key[1:]),fmt(delta(rows,key,comparator))))
        lines += ['',f'![Label efficiency]({stage}_label_efficiency.png)', '',
                  'Missing workers: '+str([s for s in states if s['stage']==stage and not s['complete']])+'.',
                  'Declared method failures: '+str([f for s in states if s['stage']==stage for f in s['method_failures']])+'.']
        (out/(filename+'.md')).write_text('\n'.join(lines)+'\n')
    theory_report(out)
    plots(out,groups,cfg)
    conclusions(out,rows,groups,cfg,decisions,confirm)


def conclusions(out,rows,groups,cfg,decisions,confirm):
    lines = ['','## Research decisions','']
    if not confirm:
        lines.append('Confirmation is incomplete or this is an implementation check. No final scientific decision is made.')
    else:
        successful = [head for head,d in decisions.items() if d['success']]
        lines.append('1. **Do shared functions improve unseen prediction?** Heads meeting the prespecified '
                     'primary criterion against fixed tanh: '+str(successful)+'. The fixed-selected comparisons '
                     'and negative controls above determine how broadly this result can be interpreted.')
        for head in cfg['primary_heads']:
            key = lambda representation: ('diagnostics','shared',representation,head)
            values = delta(rows,key('jepa_higher'),('diagnostics','shared','jepa_higher',cfg['primary_fixed']))
            lines.append(f'2. **Does it survive learned JEPA coordinates ({head})?** Higher-order recovered JEPA '
                         f'minus fixed tanh: {fmt(values)}. This diagnostic comparison is separate from oracle confirmation.')
            required = [key(r) for r in ['jepa_raw','oracle_rotation','oracle_nonlinear']]+[('oracle','shared','oracle',head)]
            if any(len(groups[k])!=len(cfg['confirmation_seeds']) for k in required):
                lines.append('3. Missing method outcomes prevent a complete paired gap diagnosis; inspect the declared failures.')
                continue
            def mean(representation):
                return np.mean([r['unseen'][r['budgets'].index(128)] for r in groups[key(representation)]])
            raw = mean('jepa_raw')
            oracle = np.mean([r['unseen'][r['budgets'].index(128)] for r in groups[('oracle','shared','oracle',head)]])
            gap = raw-oracle
            if gap<=0:
                lines.append('3. No positive mean JEPA–oracle gap exists for this head; a gap-closure diagnosis is inapplicable.')
                continue
            rotation = (raw-mean('oracle_rotation'))/gap
            nonlinear = (raw-mean('oracle_nonlinear'))/gap
            factor_error = np.mean([r['supervised_factor_mse'] for r in groups[key('oracle_nonlinear')]])
            lines.append(f'3. **What limits reuse ({head})?** Supervised rotation closes {rotation:.1%} of the mean gap; '
                         f'supervised nonlinear recovery closes {nonlinear:.1%}, with factor MSE {factor_error:.4g}.')
            if rotation>=.5:
                lines.append('A substantial gap is attributable to coordinate orientation; this diagnostic uses factor supervision.')
            elif nonlinear>=.5 and factor_error<=.05:
                lines.append('A nonlinear supervised correction restores substantial reuse where rotation does not, supporting a nonlinear-coordinate bottleneck.')
            elif factor_error<=.05:
                lines.append('Factors are recoverable by the diagnostic decoder, but that accuracy does not restore the interaction head. Mean factor MSE alone is insufficient to explain reuse.')
            else:
                lines.append('The tested decoder does not recover factors accurately enough to isolate the cause. This does not establish information loss.')
    for stage in ['oracle','diagnostics']:
        with (out/(TITLES[stage]+'.md')).open('a') as f:
            f.write('\n'.join(lines)+'\n')


def theory_report(out):
    records = defaultdict(list)
    for stage in ['oracle','theory']:
        for path in out.glob(stage+'/seed_*/*/oracle/theory.json'):
            data = read_json(path)
            observed = np.array(data['observed'],bool)
            for head,estimates in data['estimates'].items():
                a,b = estimates['128'],estimates['256']
                usable = [k for k in range(10) if not observed[k] and b['bound'][k] is not None]
                records[(path.parent.parent.name,head)].append(dict(
                    gamma_min=min(data['gamma']),error=float(np.mean(1-np.array(b['alpha']))),
                    risk=float(np.mean(np.array(b['population_pair_risk'])[~observed])),
                    covered_risk=float(np.mean([b['population_pair_risk'][k] for k in usable])) if usable else None,
                    bound=float(np.mean([b['bound'][k] for k in usable])) if usable else None,
                    violations=sum(b['population_pair_risk'][k]>b['bound'][k]+1e-10 for k in usable),
                    uncovered=sum(not observed[k] and b['bound'][k] is None for k in range(10)),
                    quadrature_change=float(np.max(abs(np.array(a['alpha'])-b['alpha'])))))
    path = out/(TITLES['theory']+'.md')
    with path.open('a') as f:
        f.write('\n## Population projection check\n\nR_ij = 1 − α_i α_j; L_pair = Σ_observed ||b_ij||² R_ij. '
                'Compare R_ij with min(1, L_pair/min(γ_i,γ_j)). This uses an ideal exact additive branch and optimal pair projection. '
                'It does not substitute a noisy training loss into a population theorem. Zero-γ pairs have no bound. '
                '128- versus 256-point Gaussian quadrature checks numerical sensitivity.\n\n')
        f.write(row('Condition / head','Min γ','Endpoint error','Population unseen risk','Covered-pair risk','Covered-pair bound','Uncovered pairs','Bound violations','Quadrature change')+'\n')
        f.write('|---|---:|---:|---:|---:|---:|---:|---:|---:|\n')
        for key,rs in sorted(records.items()):
            f.write(row('/'.join(key),*[fmt([r[k] for r in rs if r[k] is not None]) for k in ['gamma_min','error','risk','covered_risk','bound']],
                        sum(r['uncovered'] for r in rs),sum(r['violations'] for r in rs),max(r['quadrature_change'] for r in rs))+'\n')


def plots(out,groups,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for stage in TITLES:
        fig,ax = plt.subplots(figsize=(9,5))
        for key,rs in sorted(groups.items()):
            if key[0]!=stage or key[1]=='unrelated':
                continue
            include = key[-1] in (cfg['primary_heads']+['fixed_tanh10','fixed_selected10','full_dictionary']) if stage=='oracle' else key[-1]=='shared_moments'
            if not include:
                continue
            budgets = [n for n in rs[0]['budgets'] if n!=rs[0]['budgets'][-1]]
            metric = 'reserved_unseen' if stage=='theory' else 'unseen'
            stats = [interval([r[metric][r['budgets'].index(n)] for r in rs]) for n in budgets]
            label = key[-1] if stage=='oracle' else key[2] if stage=='diagnostics' else key[1]
            line, = ax.plot(budgets,[s['mean'] for s in stats],'o-',label=label)
            ax.fill_between(budgets,[s['ci95'][0] for s in stats],[s['ci95'][1] for s in stats],color=line.get_color(),alpha=.1)
        ax.set_xscale('log',base=2)
        ax.set_xlabel('Training labels (+ equal validation labels)')
        ax.set_ylabel(('Original held-out pair' if stage=='theory' else 'Unseen-pair')+' MSE; world-level 95% intervals')
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out/(stage+'_label_efficiency.png'),dpi=160)
        plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--phase',choices=['smoke','confirmation'],required=True)
    a = p.parse_args()
    report(a.input,a.phase)
