"""Aggregate paired frozen-head results without selecting on test performance."""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import t
from src.common import ROOT, save, sha, interval

METHODS = ['base_only', 'full_expansion', 'top_three', 'random_products',
           'random_projection', 'random_balanced', 'sorted_balanced',
           'full_covariance', 'coverage_constrained']
LABELS = ['Base only', 'Full expansion (6)', 'Top three', 'Random products',
          'Random projection', 'Random balanced', 'Sorted balanced',
          'Full covariance', 'Coverage constrained']


def metric(row, name):
    for key in name.split('.'):
        row = row[key]
    return float(row)


def summarize(values, confidence=.95):
    result = interval(values)
    a = np.array(values)
    half = float(t.ppf((1+confidence)/2, len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0.
    result['interval'] = [result['mean']-half, result['mean']+half]
    result['confidence'] = confidence
    return result


def paired(records, first, second, confidence=.95):
    out = {}
    for key in ['head_prediction.explained_variance', 'representation_prediction.explained_variance',
                'common_prediction.explained_variance', 'mean_error', 'worst_error', 'p90_error']:
        values = [metric(r['methods'][first], key)-metric(r['methods'][second], key) for r in records]
        out[key] = summarize(values, confidence if 'prediction' in key else .95)
    errors = np.array([np.array(r['methods'][first]['product_errors'])-
                       r['methods'][second]['product_errors'] for r in records])
    upper = errors.mean(0)+t.ppf(1-.05/6, len(records)-1)*errors.std(0, ddof=1)/np.sqrt(len(records))
    out['per_product_differences'] = [interval(errors[:, j]) for j in range(6)]
    out['simultaneous_one_sided_95_upper'] = upper
    out['all_products_within_margin'] = bool(np.all(upper <= records[0]['config']['coverage_margin']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--allow-partial', action='store_true')
    a = p.parse_args()
    paths = sorted(a.input.glob('s*/complete.json'))
    records = [json.loads(f.read_text()) for f in paths]
    if not records:
        raise ValueError('No completed seeds')
    cfg = records[0]['config']
    if not a.allow_partial:
        assert [r['seed'] for r in records] == cfg['seeds']
    fingerprints, conditions = [], []
    for path, r in zip(paths, records):
        assert r['complete'] and r['config'] == cfg
        fitted_path = path.parent/'fitted_heads.json'
        assert sha(fitted_path) == r['fitted_heads_sha256']
        fitted = json.loads(fitted_path.read_text())
        assert not fitted['latent_labels_used']
        assert set(r['methods']) == set(METHODS)
        for name, h in fitted['heads'].items():
            width = 0 if name == 'base_only' else 6 if name == 'full_expansion' else 3
            assert np.array(h['matrix']).shape[0] == width
            if width:
                conditions.append(h['head_covariance_condition'])
        for name, digest in r['source_hashes'].items():
            assert sha(path.parent/'source_snapshot'/name) == digest
        fingerprints += [v['observations'] for v in r['data_hashes'].values()]
        assert r['methods']['full_expansion']['worst_error'] < 1e-12
    assert len(set(fingerprints)) == len(fingerprints), 'Duplicated observation split'
    report = a.input/'report'
    report.mkdir(exist_ok=True)
    summary = {}
    common = ['mean_error', 'worst_error', 'p90_error', 'common_prediction.explained_variance']
    for method in METHODS:
        keys = common + ([] if method == 'base_only' else
                         ['head_prediction.explained_variance', 'head_prediction.mse',
                          'representation_prediction.explained_variance'])
        summary[method] = {k: interval([metric(r['methods'][method], k) for r in records]) for k in keys}
        summary[method]['product_errors'] = [interval([r['methods'][method]['product_errors'][j] for r in records])
                                             for j in range(6)]
    comparisons = {}
    for first, second in [('full_covariance', 'sorted_balanced'), ('full_covariance', 'random_balanced'),
                          ('coverage_constrained', 'sorted_balanced')]:
        confidence = .975 if first == 'full_covariance' else .95
        comparisons[first+' minus '+second] = paired(records, first, second, confidence)
    covariance = {key: interval([r['covariance'][key] for r in records]) for key in
                  ['off_diagonal_energy', 'total_energy', 'off_diagonal_fraction',
                   'observed_off_diagonal_energy', 'noise_energy']}
    curves = {}
    per_seed_labels = {}
    for name in METHODS:
        curves[name] = {}
        for n in cfg['label_budgets']:
            curves[name][n] = {}
            for readout in ['dense_errors', 'one_coordinate_errors']:
                values = [float(np.mean([v[readout] for v in r['label_rows']
                                        if v['method'] == name and v['budget'] == n])) for r in records]
                curves[name][n][readout] = interval(values)
                per_seed_labels[(name, n, readout)] = np.array(values)
    label_comparisons = {}
    for first, second in [('full_covariance', 'sorted_balanced'), ('coverage_constrained', 'sorted_balanced'),
                          ('sorted_balanced', 'base_only')]:
        label_comparisons[first+' minus '+second] = {
            str(n): {readout: interval(per_seed_labels[first, n, readout]-per_seed_labels[second, n, readout])
                     for readout in ['dense_errors', 'one_coordinate_errors']} for n in cfg['label_budgets']}
    cost = dict(head_fit_seconds=interval([r['fit_seconds'] for r in records]),
                total_seconds=sum(r['seconds'] for r in records),
                per_seed_seconds=interval([r['seconds'] for r in records]))
    save(report/'tables.json', dict(seeds=[r['seed'] for r in records], methods=summary,
        comparisons=comparisons, covariance=covariance, label_curves=curves,
        label_comparisons=label_comparisons, costs=cost))
    audit = dict(complete_seeds=len(records), source_snapshots_verified=True,
        unique_splits=len(fingerprints), fitted_head_hashes_verified=True,
        head_covariance_condition_range=[min(conditions), max(conditions)],
        selected_different_from_sorted=sum(r['selection']['group_indices']['full_covariance'] !=
                                          r['selection']['group_indices']['sorted_balanced'] for r in records),
        constrained_different_from_sorted=sum(r['selection']['group_indices']['coverage_constrained'] !=
                                             r['selection']['group_indices']['sorted_balanced'] for r in records),
        raw_result_hashes={str(f.relative_to(a.input)): sha(f) for f in paths})
    save(report/'audit.json', audit)
    with (report/'product_errors.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'product', 'mean_mse', 'ci95_low', 'ci95_high'])
        for method in METHODS:
            for pair, result in zip(['U1U2', 'U1U3', 'U1U4', 'U2U3', 'U2U4', 'U3U4'],
                                    summary[method]['product_errors']):
                writer.writerow([method, pair, result['mean'], *result['ci95']])
    fields = ['seed', 'method', 'head_ev', 'representation_head_ev', 'common_ev', 'mean_error',
              'worst_error', 'p90_error'] + [f'product_{j}_error' for j in range(6)]
    with (report/'per_seed.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            for method in METHODS:
                m = r['methods'][method]
                writer.writerow(dict(seed=r['seed'], method=method,
                    head_ev=m.get('head_prediction', {}).get('explained_variance', ''),
                    representation_head_ev=m.get('representation_prediction', {}).get('explained_variance', ''),
                    common_ev=m['common_prediction']['explained_variance'],
                    **{k: m[k] for k in ['mean_error', 'worst_error', 'p90_error']},
                    **{f'product_{j}_error': value for j, value in enumerate(m['product_errors'])}))
    with (report/'comparison.md').open('w') as f:
        f.write('| Method | H→H EV | [U,H]→H EV | Common six-target EV | Mean error | Worst error | P90 |\n')
        f.write('|---|---:|---:|---:|---:|---:|---:|\n')
        for name, label in zip(METHODS, LABELS):
            row = summary[name]
            get = lambda key: f"{row[key]['mean']:.4f}" if key in row else '—'
            keys = ['head_prediction.explained_variance', 'representation_prediction.explained_variance',
                    'common_prediction.explained_variance', 'mean_error', 'worst_error', 'p90_error']
            f.write('| '+label+' | '+' | '.join(get(k) for k in keys)+' |\n')
    plot(report, records, summary, curves, cfg)
    print(json.dumps(dict(audit=audit, comparisons=comparisons, covariance=covariance, costs=cost), indent=2,
                     default=lambda x: x.tolist()))


def plot(report, records, summary, curves, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = plt.get_cmap('tab10').colors
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for ax, key in zip(axes, ['mean_error', 'worst_error']):
        for r in records:
            ax.scatter([c[key] for c in r['candidate_results']],
                       [c['head_prediction']['explained_variance'] for c in r['candidate_results']],
                       color='gray', alpha=.14, s=10)
        for i, (name, label) in enumerate(zip(METHODS[1:], LABELS[1:])):
            x, y = summary[name][key], summary[name]['head_prediction.explained_variance']
            ax.errorbar(x['mean'], y['mean'], xerr=x['mean']-x['ci95'][0], yerr=y['mean']-y['ci95'][0],
                        fmt='o', color=colors[i], label=label, capsize=2, markersize=5)
        ax.set_xlabel(('Mean' if key == 'mean_error' else 'Worst')+' product MSE (lower is better)')
        ax.set_ylabel('Head-to-head explained variance (higher is better)')
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8, loc='best')
    fig.suptitle('Frozen learned JEPA: coverage versus prediction; seed means ± 95% CI\nGray: all 15 partitions for each seed, evaluation only')
    fig.tight_layout()
    fig.savefig(report/'prediction_coverage.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, key, title in zip(axes, ['dense_errors', 'one_coordinate_errors'], ['Dense linear', 'One coordinate + intercept']):
        for i, (name, label) in enumerate(zip(METHODS, LABELS)):
            if name in ['random_products', 'random_projection', 'random_balanced']:
                continue
            y = [curves[name][n][key]['mean'] for n in cfg['label_budgets']]
            lo = [curves[name][n][key]['ci95'][0] for n in cfg['label_budgets']]
            hi = [curves[name][n][key]['ci95'][1] for n in cfg['label_budgets']]
            ax.plot(cfg['label_budgets'], y, 'o-', color=colors[i], label=label, markersize=3)
            ax.fill_between(cfg['label_budgets'], lo, hi, color=colors[i], alpha=.08)
        ax.set_xscale('log', base=2)
        ax.set_title(title)
        ax.set_xlabel('Training labels (+ equal validation budget)')
        ax.set_ylabel('True latent product MSE; noiseless test targets')
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=8)
    fig.suptitle('Evaluation-only labels; tasks/noise averaged within each seed')
    fig.tight_layout()
    fig.savefig(report/'latent_learning_curves.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
