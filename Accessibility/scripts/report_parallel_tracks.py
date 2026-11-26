"""Execution gates and paired summaries, with no test-outcome selection."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.common import read_json, save, interval

TITLES = dict(D1='INFORMATION_PRESERVATION_RESULTS',D2='FACTOR_FREE_COMPOSITIONALITY_RESULTS',
              D3='MULTIFUNCTION_COMPOSITIONALITY_RESULTS',D4='REAL_DATA_COMPOSITIONALITY_RESULTS',
              D5='KERNEL_COMPOSITIONALITY_RESULTS')


def gate(root,track):
    cfg = read_json(root/'config.json')[track]
    for seed in cfg['smoke_seeds']:
        path = root/track/'smoke'/f'seed_{seed}'
        complete = read_json(path/'complete.json')
        assert complete['complete'] and not complete['quick'],str(path)
        for file in path.rglob('readouts.npz'):
            with np.load(file) as data:
                assert data.files, str(file)
                assert all(np.isfinite(a).all() for a in data.values()),str(file)
        if track=='D1':
            assert len(complete['rows'])==175
            assert all(np.isfinite(row['mse']).all() and len(row['mse'])==20 for row in complete['rows'])
    save(root/track/'gate.json',dict(passed=True,performance_used=False,seeds=cfg['smoke_seeds']))


def formatted(values):
    if not values:
        return 'missing'
    s = interval(values)
    return f"{s['mean']:.5g} [{s['ci95'][0]:.5g}, {s['ci95'][1]:.5g}], n={s['n']}"


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def report(root,track,phase):
    cfg = read_json(root/'config.json')[track]
    records,missing = [],[]
    for seed in cfg[phase+'_seeds']:
        path = root/track/phase/f'seed_{seed}'
        if not (path/'complete.json').exists():
            missing.append(seed)
            continue
        done = read_json(path/'complete.json')
        manifest = read_json(path/'manifest.json') if (path/'manifest.json').exists() else {}
        if track=='D1':
            observed = np.asarray(manifest['observed'],bool)
            for row in done['rows']:
                error = np.array(row['mse'])
                for target,values in [('factors',error[:5]),('functions',error[5:10]),
                                      ('observed',error[10:][observed]),('unseen',error[10:][~observed])]:
                    records.append(dict(seed=seed,condition=row['representation'],method=row['decoder'],
                        target=target,n=row['n'],mse=float(values.mean()),
                        validation=float(np.mean(row['validation_mse']))))
        else:
            for row in read_json(path/'rows.json'):
                if track=='D4':
                    for target,key in [('pairs','pair_mse'),('triple','triple_mse')]:
                        records.append(dict(seed=seed,condition=row['test'],method=row['method'],
                            target=target,n=row['budget'],mse=float(row[key])))
                    continue
                for i,n in enumerate(row['budgets']):
                    condition = f"r{row['rank']}/{row['condition']}" if track=='D3' else row['condition']
                    records.append(dict(seed=seed,condition=condition,method=row['method'],
                        target=row.get('target','generating'),n=n,mse=float(row['unseen'][i])))
    groups = defaultdict(list)
    for row in records:
        groups[(row['condition'],row['target'],row['method'],row['n'])].append(row['mse'])
    lines = ['# '+TITLES[track].replace('_',' ').title(),' ',
        f'Status: {phase}; {len(cfg[phase+"_seeds"])-len(missing)}/{len(cfg[phase+"_seeds"])} workers completed. Missing seeds: {missing}.','',
        'Training-label counts receive an equal validation-label budget. Intervals are paired-world descriptive 95% Student-t intervals for differences, '
        'and marginal world-level intervals for table means. D4 seeds instead measure training/sampling variation on one dataset. '
        'Large-label noiseless diagnostics are separate from noisy-label curves. Implementation-check outcomes are not confirmatory results.','']
    if track=='D1':
        lines += ['All decoders are explicitly supervised diagnostics. Finite-decoder error bounds optimal risk from above; failure does not prove information loss. '
                  'Kernel ridge uses all centers through n=512 and a 512-center Nyström approximation thereafter. Networks jointly receive factor/function/pair targets.','']
        selected = {}
        for row in records:
            key = (row['seed'],row['condition'],row['n'])
            candidate = (row['validation'],row['method'])
            if key not in selected or candidate<selected[key]:
                selected[key] = candidate
        envelope = defaultdict(list)
        for row in records:
            key = (row['seed'],row['condition'],row['n'])
            if row['method']==selected[key][1]:
                envelope[(row['condition'],row['target'],row['n'])].append(row['mse'])
        lines += ['Validation-selected reader envelope (one joint-target decoder per representation/budget/world; test targets never select it):','',
                  table(['Representation','Target','Training labels','Test MSE [95% CI]'],
                        [[c,t,n,formatted(v)] for (c,t,n),v in sorted(envelope.items())]),'']
    rows = [[c,t,m,n,formatted(v)] for (c,t,m,n),v in sorted(groups.items())]
    lines.append(table(['Condition','Target','Method','Training labels','Test MSE [95% CI]'],rows))
    contrast = None
    if track=='D1':
        left=('jepa_raw','unseen','mlp256x3',16384)
        right=('observations','unseen','mlp256x3',16384)
        contrast='Raw JEPA minus raw observations, largest network, 16,384 noiseless labels'
    elif track=='D2':
        left=('jepa_raw','generating','projected_shared10',128)
        right=('jepa_raw','generating','fixed_tanh10',128)
        contrast='Projected shared minus fixed tanh, raw JEPA, 128 labels'
    elif track=='D4':
        left=('heldout','pairs','projected_shared15',128)
        right=('heldout','pairs','fixed_selected15',128)
        contrast='Exploratory projected shared minus selected fixed, held-out combinations, 128 labels'
    elif track=='D5':
        left=('oracle','generating','learned_rbf',128)
        right=('oracle','generating','shared_moments',128)
        contrast='RBF shared kernel minus shared moments, oracle coordinates, 128 labels'
    if contrast:
        index = {(r['condition'],r['target'],r['method'],r['n'],r['seed']):r['mse'] for r in records}
        differences = [index[left+(s,)]-index[right+(s,)] for s in cfg[phase+'_seeds']
                       if left+(s,) in index and right+(s,) in index]
        lines += ['', 'Primary comparison: '+contrast+': **'+formatted(differences)+'**.']
    if track=='D3':
        population = defaultdict(list)
        primary = defaultdict(dict)
        for seed in cfg[phase+'_seeds']:
            path = root/track/phase/f'seed_{seed}'
            if not (path/'rows.json').exists():
                continue
            for row in read_json(path/'rows.json'):
                if row['method']!='shared_spectral':
                    continue
                case = path/f"r{row['rank']}_{row['condition']}"
                world = read_json(case/'frozen.json')['world']
                estimates = read_json(case/'population.json')
                a,b = estimates[:2]
                mask = np.asarray(world['reserved_unseen'],bool)
                actual_absent = ~np.asarray(world['observed'],bool)
                risk = np.asarray(b['worst_target_risk'])
                covered = [i for i in np.flatnonzero(actual_absent) if b['bound'][i] is not None]
                population[(row['rank'],row['condition'])].append(dict(
                    gamma=float(np.min(b['gamma'])),risk=float(risk[mask].mean()),
                    dictionary_error=float(np.mean(b['dictionary_worst_direction_error'])),
                    violations=sum(risk[i]>b['bound'][i]+1e-6 for i in covered),
                    quadrature=max(float(np.max(abs(risk-np.asarray(e['worst_target_risk'])))) for e in estimates)))
                if row['rank']==3 and row['condition'] in ['rankdef','well']:
                    primary[row['condition']][seed]=float(risk[mask].mean())
        lines += ['', 'Population checks use original reserved pairs, actual-law function spaces and ideal pair projection; '
                  'they are distinct from finite-label MSE. Bound violations are counted only for actual absent pairs with positive coverage.','',
                  table(['r','Condition','Min coverage [95% CI]','Reserved worst-target risk [95% CI]',
                         'Dictionary projection error','Bound violations','Max quadrature change'],
                    [[r,c,formatted([v['gamma'] for v in values]),formatted([v['risk'] for v in values]),
                      formatted([v['dictionary_error'] for v in values]),sum(v['violations'] for v in values),
                      max(v['quadrature'] for v in values)] for (r,c),values in sorted(population.items())]),'',
                  'Primary r=3 rank-deficient minus well-covered worst-target population risk: '+
                  formatted([primary['rankdef'][s]-primary['well'][s] for s in cfg[phase+'_seeds']
                             if s in primary['rankdef'] and s in primary['well']])+'.']
    lines += ['', 'Interpretation follows the frozen protocol; no claim of general compositionality, information loss, '
              'or population optimality follows from a successful finite probe alone. Raw checkpoints and per-world outcomes are retained.']
    out = root/track/phase
    out.mkdir(parents=True,exist_ok=True)
    save(out/'summary.json',dict(records=records,missing=missing))
    plot_curves(out,track,records)
    lines += ['', '![Paired label-efficiency curves](label_efficiency.png)']
    (out/(TITLES[track]+'.md')).write_text('\n'.join(lines)+'\n')


def plot_curves(out,track,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    choices = dict(D1=('jepa_raw','unseen'),D2=('jepa_raw','generating'),
                   D3=('r3/well','generating'),D4=('heldout','pairs'),D5=('oracle','generating'))
    condition,target = choices[track]
    groups = defaultdict(lambda:defaultdict(list))
    for r in records:
        if (r['condition'],r['target'])==(condition,target) and r['n']<=512:
            groups[r['method']][r['n']].append(r['mse'])
    fig,ax = plt.subplots(figsize=(8,4.5))
    for method,budgets in sorted(groups.items()):
        ns = sorted(budgets)
        estimates = [interval(budgets[n]) for n in ns]
        line, = ax.plot(ns,[s['mean'] for s in estimates],'o-',label=method)
        ax.fill_between(ns,[s['ci95'][0] for s in estimates],[s['ci95'][1] for s in estimates],
                        color=line.get_color(),alpha=.1)
    ax.set_xscale('log',base=2)
    ax.set_xlabel('Training labels (+ equal validation labels)')
    ax.set_ylabel('Test MSE; descriptive 95% intervals')
    ax.set_title(f'{track}: {condition}, {target}')
    if groups:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/'label_efficiency.png',dpi=160)
    plt.close(fig)


def synthesis(root):
    lines = ['# Compositionality research synthesis','','Prespecified tracks, separate assumptions and statistical units.','']
    summaries = {}
    for track,title in TITLES.items():
        p = root/track/'confirmation'/(title+'.md')
        lines.append(f'- {track}: '+(f'[{title}]({p})' if p.exists() else 'report not available; no result claimed'))
        summary = p.parent/'summary.json'
        summaries[track] = read_json(summary) if summary.exists() else dict(records=[],missing='not reported')
    def values(track,key):
        return {r['seed']:r['mse'] for r in summaries[track]['records']
                if (r['condition'],r['target'],r['method'],r['n'])==key}
    def paired(track,left,right):
        a,b = values(track,left),values(track,right)
        return formatted([a[s]-b[s] for s in sorted(a.keys()&b.keys())])
    lines += ['', '## 1. Does JEPA preserve the required information?', '',
              'With 16,384 noiseless diagnostic examples, largest-network absent-pair MSE:', '',
              table(['Input','MSE [95% CI]'],[[c,formatted(list(values('D1',(c,'unseen','mlp256x3',16384)).values()))]
                    for c in ['observations','jepa_raw','jepa_dsreg','jepa_higher','ica']]), '',
              'Raw JEPA minus raw observations: '+paired('D1',('jepa_raw','unseen','mlp256x3',16384),
                     ('observations','unseen','mlp256x3',16384))+'. Finite-reader performance gives attainable '
              'upper bounds on optimal risk. A remaining gap cannot distinguish irreversible loss from inadequate '
              'capacity/data/optimization. Consult factor/function curves and the validation-selected envelope before '
              'attributing the interaction gap to factor recovery.', '',
              '## 2. Are disentangled coordinates necessary?', '',
              'The full quadratic linear-mixing invariance control is enforced before each D2 worker completes. '
              'This establishes the intended algebraic accessibility control, conditional on invertible linear mixing. '
              'For nonlinear generating targets, projected-shared minus fixed-tanh MSE on raw JEPA at128 labels: '+
              paired('D2',('jepa_raw','generating','projected_shared10',128),('jepa_raw','generating','fixed_tanh10',128))+'. '
              'A learned projection may itself recover factor-aligned directions; a good result alone would not prove '
              'that its internal computation avoids disentanglement. Full quadratic spaces need not suffice under nonlinear mixing.', '',
              '## 3. Does local multi-function coverage predict recovery?', '']
    d3 = root/'D3/confirmation'/ (TITLES['D3']+'.md')
    if d3.exists():
        lines += [line for line in d3.read_text().splitlines() if line.startswith('Primary r=3')]
    else:
        lines.append('No D3 result available.')
    lines += ['This compares function-space worst directions, separately from finite-label MSE. Coverage, dictionary '
              'approximation and quadrature sensitivity must be read together; the known conditional projection theorem '
              'does not guarantee that the finite moment estimator reaches the required optimum.', '',
              '## 4. Does the approach transfer to established images?', '',
              'Shapes3D projected-shared minus observation-selected fixed15, at128 labels: held-out combinations '+
              paired('D4',('heldout','pairs','projected_shared15',128),('heldout','pairs','fixed_selected15',128))+
              '; IID '+paired('D4',('iid','pairs','projected_shared15',128),('iid','pairs','fixed_selected15',128))+
              '. Three seeds describe one proof-of-concept dataset and fixed task family. They do not establish '
              'cross-dataset transfer or interactions absent from image generation. SmallNORB and MPI3D remain unrun.', '',
              '## 5. Do learned kernels improve compact accessibility?', '',
              'Learned RBF minus original shared moments at128 labels: oracle '+
              paired('D5',('oracle','generating','learned_rbf',128),('oracle','generating','shared_moments',128))+
              '; higher-order JEPA '+paired('D5',('jepa_higher','generating','learned_rbf',128),
                                           ('jepa_higher','generating','shared_moments',128))+'. '
              'The oracle practical threshold is0.002 MSE; the paired upper endpoint must also be below zero. '
              'Matérn and large kernel-ridge references are secondary, and universal kernel approximation is not a new theorem.', '',
              'The synthetic guarantees remain conditional on coordinate structure, function sharing, local coverage and '
              'bounded downstream readouts. These experiments test which assumptions can be weakened; they do not '
              'establish a general-purpose guarantee for self-supervised representations. Missing tracks or failures above '
              'remain incomplete rather than evidence for a negative scientific conclusion.']
    (root/'COMPOSITIONALITY_RESEARCH_SYNTHESIS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--track',choices=list(TITLES))
    p.add_argument('--phase',default='confirmation')
    p.add_argument('--mode',choices=['gate','report','synthesis'],required=True)
    a = p.parse_args()
    if a.mode=='gate':gate(a.output,a.track)
    elif a.mode=='report':report(a.output,a.track,a.phase)
    else:
        for track in TITLES:
            report(a.output,track,'confirmation')
        synthesis(a.output)
