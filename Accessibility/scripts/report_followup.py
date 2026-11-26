"""Audit paired baselines against frozen GPU results and aggregate by seed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import ROOT, save, sha, interval
from report import aggregate, csv_save


def read(path):
    return json.loads(Path(path).read_text())


def main(root, source):
    manifest = read(root/'manifest.json')
    summary = read(root/'summary.json')
    assert summary['complete'] and len(summary['runs']) == len(manifest['tasks'])
    runs = []
    for item in summary['runs']:
        path = root/item['run']/'complete.json'
        assert sha(path) == item['sha256']
        r = read(path)
        assert sha(path.parent/'unlabeled_axes.npz') == r['unlabeled_axes_sha256']
        runs.append(r)
    axes, probes, budgets, pairs = [], [], [], []
    originals = {}
    max_replay_error = 0.
    for r in runs:
        task = r['task']
        if task['kind'] == 'learned':
            old_a = read(source/'axis_recovery'/task['run']/'complete.json')
            old_p = read(source/'probes'/task['run']/'complete.json')
            checkpoint = source/'learned_jepa'/task['run']/'final.pt'
            assert sha(checkpoint) == old_a['checkpoint_sha256'] == old_p['checkpoint_sha256'] == r['provenance']['checkpoint_sha256']
            for recovery, metrics in old_a['metrics'].items():
                for metric in ['axis_mse', 'pair_product_mse']:
                    max_replay_error = max(max_replay_error, abs(metrics[metric]-r['metrics'][recovery][metric]))
            key = lambda row: tuple(row[k] for k in ['recovery', 'readout', 'rep', 'n'])
            old_rows = {key(row): row for row in old_p['rows']}
            for row in r['rows']:
                if key(row) in old_rows:
                    old = old_rows[key(row)]
                    assert row['task_pair'] == old['task_pair']
                    max_replay_error = max(max_replay_error, abs(row['excess_mse']-old['excess_mse']))
        label = ('pca_' + task['block'] if task['kind'] == 'pca' else
                 task['layout'] + '_' + task['anchor'] if task['kind'] == 'dependency' else 'mlp_logdet_replay')
        meta = dict(world=task['world']['name'], representation=label, seed=task['seed'])
        for recovery, metrics in r['metrics'].items():
            axes.append(dict(**meta, recovery=recovery, **{k:v for k,v in metrics.items() if k != 'naming'}))
        probes.extend(dict(**meta, **row) for row in r['rows'])
        for method in ['dsreg', 'dsreg_extended']:
            b = r['diagnostics'][method]
            budgets.append(dict(**meta, method=method, steps=b['steps'], restarts=b['restarts'],
                                train_l1=b['criterion_after'], heldout_l1=b['heldout_l1'],
                                seconds=b['elapsed_seconds'], moment_seconds=r['diagnostics']['moment_seconds']))
        if task['kind'] != 'pca':
            continue
        for arch in manifest['original_config']['architectures']:
            for objective in manifest['original_config']['objectives']:
                name = f"{meta['world']}__{arch}__{objective}__s{meta['seed']}"
                if name not in originals:
                    a = read(source/'axis_recovery'/name/'complete.json')
                    p = read(source/'probes'/name/'complete.json')
                    assert a['checkpoint_sha256'] == p['checkpoint_sha256'] == sha(source/'learned_jepa'/name/'final.pt')
                    originals[name] = (a, p)
                a, p = originals[name]
                comparison = dict(world=meta['world'], baseline=label, architecture=arch,
                                  objective=objective, seed=meta['seed'])
                base_rows = {(row['recovery'], row['readout'], row['rep'], row['n']):row for row in r['rows']}
                for row in p['rows']:
                    b = base_rows[(row['recovery'], row['readout'], row['rep'], row['n'])]
                    assert row['task_pair'] == b['task_pair']
                    pairs.append(dict(**comparison, recovery=row['recovery'], readout=row['readout'],
                                      n=row['n'], rep=row['rep'], target_metric='excess_mse',
                                      learned_minus_pca=row['excess_mse']-b['excess_mse']))
                for recovery in a['metrics']:
                    pairs.append(dict(**comparison, recovery=recovery, readout='signed_permutation', n=0, rep=0,
                                      target_metric='pair_product_mse', learned_minus_pca=a['metrics'][recovery]['pair_product_mse']-r['metrics'][recovery]['pair_product_mse']))
    assert max_replay_error < 1e-8, f'Original pipeline changed: {max_replay_error}'
    # The original worlds and sampling implementation must be unchanged.
    assert sha(ROOT/'src/data.py') == sha(source/'source_snapshot/src/data.py')
    fingerprints = defaultdict(set)
    for r in runs:
        if r['rows']:
            fingerprints[(r['task']['world']['name'], r['task']['seed'])].add(tuple(r['provenance']['downstream']))
    assert all(len(values) == 1 for values in fingerprints.values())
    out = root/'report'
    out.mkdir(exist_ok=True)
    keys = ['world', 'representation']
    tables = dict(
        axes=aggregate(axes, keys+['recovery'], ['axis_mse','pair_product_mse'], 'seed'),
        probes=aggregate(probes, keys+['recovery','readout','n'], ['excess_mse'], 'seed'),
        budgets=aggregate(budgets, keys+['method'], ['train_l1','heldout_l1','seconds','moment_seconds'], 'seed'),
        paired=aggregate(pairs, ['world','baseline','architecture','objective','recovery','readout','n','target_metric'], ['learned_minus_pca'], 'seed'))
    for label, rows in tables.items():
        csv_save(out/(label+'.csv'), rows)
    save(out/'tables.json', tables)
    save(out/'paired_per_seed_and_task.json', pairs)
    save(out/'audit.json', dict(runs=len(runs), original_checkpoints_verified=len(originals),
         replay_max_absolute_error=max_replay_error, shared_task_hashes_verified=True,
         original_data_source_unchanged=True, report_source_sha256=sha(__file__),
         ci='Pointwise Student-t over three seeds; average tasks within seed first',
         source=str(source), followup_manifest_sha256=sha(root/'manifest.json')))
    # Primary paired comparison; original learned models are reused unchanged.
    rows = []
    for s in manifest['plan']['seeds']:
        name = f'd8_anisotropic_nonlinear__mlp__logdet__s{s}'
        a, _ = originals[name]
        rows.append([next(r['metrics']['residual_joint']['pair_product_mse'] for r in runs
                          if r['task']['kind'] == 'pca' and r['task']['seed'] == s and
                          r['task']['block'] == 'linear_block' and len(r['task']['world']['rho']) == 8),
                     a['metrics']['residual_joint']['pair_product_mse'], a['metrics']['none']['pair_product_mse']])
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for s, values in zip(manifest['plan']['seeds'], rows):
        ax.plot(range(3), values, 'o-', alpha=.7, label=f'Seed {s}')
    ax.set_xticks(range(3), ['Linear-block PCA\n+ recovery', 'Learned logdet MLP\n+ recovery', 'Learned logdet MLP\nno recovery'])
    ax.set_ylabel('Pair-product reconstruction MSE')
    ax.set_title('Paired observations, recovery budgets and evaluation splits')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    fig.savefig(out/'paired_pca.png', dpi=160)
    plt.close(fig)
    print(json.dumps(dict(audit=read(out/'audit.json'), primary_means=np.mean(rows, axis=0).tolist()), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--source', type=Path, default=ROOT/'results/slurm_4647432')
    a = p.parse_args()
    main(a.input, a.source)
