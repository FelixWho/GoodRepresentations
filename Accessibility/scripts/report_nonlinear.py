"""Paired nonlinear-world comparisons, without selecting away failed methods."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.common import save, sha
from report import aggregate, csv_save


def main(root):
    manifest = json.loads((root/'manifest.json').read_text())
    cfg = manifest['config']
    for filename, fingerprint in manifest['source_hashes'].items():
        assert sha(root/'source_snapshot'/filename) == fingerprint
    summary = json.loads((root/'summary.json').read_text())
    expected = len(cfg['seeds'])*(len(cfg['objectives'])+len(cfg['observation_methods']))
    assert summary['complete'] and len(summary['runs']) == expected
    runs, axes, probes, quality, paired = {}, [], [], [], []
    dense_drift = dense_relative_drift = 0.
    for item in summary['runs']:
        folder = root/item['run']
        assert sha(folder/'complete.json') == item['sha256']
        r = json.loads((folder/'complete.json').read_text())
        fit = folder/('encoder.pt' if r['method'] in cfg['objectives'] else 'observation_fit.npz')
        assert sha(fit) == r['representation_sha256']
        assert sha(folder/'unlabeled_axes.npz') == r['unlabeled_axes_sha256']
        runs[r['method'], r['seed']] = r
        meta = dict(method=r['method'], seed=r['seed'])
        axes.extend(dict(**meta, recovery=k, **{a:b for a,b in v.items() if a != 'naming'}) for k,v in r['metrics'].items())
        probes.extend(dict(**meta, **row) for row in r['rows'])
        views = r['quality_after_whitening']['views']
        quality.append(dict(**meta, covariance_rmse=max(v['covariance_rmse'] for v in views),
             gaussian_cf=max(v['gaussian_cf_unbiased'] for v in views),
             min_eigenvalue=min(min(v['eigenvalues']) for v in views),
             orthogonal_premise_mse=r['orthogonal_premise_mse'],
             affine_observation_to_latent_mse=r['affine_observation_to_latent_mse'], fit_seconds=r['fit']['seconds']))
        base = {(p['n'],p['rep']):p for p in r['rows'] if p['recovery']=='none' and p['readout']=='dense_ridge'}
        for p in r['rows']:
            if p['readout']=='dense_ridge' and not p['recovery'].startswith('dsreg'):
                original = base[p['n'],p['rep']]
                difference = abs(p['excess_mse']-original['excess_mse'])
                dense_drift = max(dense_drift, difference)
                dense_relative_drift = max(dense_relative_drift, difference/max(1., abs(original['excess_mse'])))
                assert p['lambda_'] == original['lambda_']
                # High-degree observations can produce very large failed-probe
                # risks. Check relative accuracy as well as absolute rounding.
                assert np.isclose(p['excess_mse'], original['excess_mse'], rtol=1e-9, atol=1e-8)
    for s in cfg['seeds']:
        reference = runs['jepa', s]
        for method in cfg['objectives']+cfg['observation_methods']:
            if method == 'jepa':
                continue
            other = runs[method, s]
            assert reference['downstream_fingerprints'] == other['downstream_fingerprints']
            assert reference['fit']['pool_observations_sha256'] == other['fit']['pool_observations_sha256']
            for recovery in reference['metrics']:
                paired.append(dict(comparator=method, seed=s, recovery=recovery, readout='signed_permutation', n=0,
                    target='pair_product_mse', difference=reference['metrics'][recovery]['pair_product_mse']-other['metrics'][recovery]['pair_product_mse']))
            lookup = {(p['recovery'],p['readout'],p['n'],p['rep']):p for p in other['rows']}
            for row in reference['rows']:
                b = lookup[row['recovery'],row['readout'],row['n'],row['rep']]
                assert row['task_pair'] == b['task_pair']
                paired.append(dict(comparator=method, seed=s, recovery=row['recovery'], readout=row['readout'], n=row['n'],
                                    target='excess_mse', difference=row['excess_mse']-b['excess_mse']))
    tables = dict(axes=aggregate(axes,['method','recovery'],['axis_mse','pair_product_mse'],'seed'),
                  probes=aggregate(probes,['method','recovery','readout','n'],['excess_mse'],'seed'),
                  quality=aggregate(quality,['method'],[k for k in quality[0] if k not in ['method','seed']],'seed'),
                  paired=aggregate(paired,['comparator','recovery','readout','n','target'],['difference'],'seed'))
    out = root/'report'
    out.mkdir(exist_ok=True)
    for name, rows in tables.items():
        csv_save(out/(name+'.csv'), rows)
    save(out/'tables.json',tables)
    save(out/'audit.json',dict(complete_runs=len(runs), hashes_verified=True, source_snapshot_verified=True,
         shared_examples_and_noise=True,
         dense_invariance_max=dense_drift, dense_invariance_scaled_max=dense_relative_drift,
         dense_tolerance=dict(rtol=1e-9, atol=1e-8), source_manifest_sha256=sha(root/'manifest.json'),
         report_source_sha256=sha(__file__), ci='Pointwise Student-t, three independent seeds; task averages within seed',
         sign='Negative paired JEPA-minus-comparator differences favor JEPA'))
    methods = cfg['objectives']+cfg['observation_methods']
    fig, ax = plt.subplots(figsize=(11,4), constrained_layout=True)
    for s in cfg['seeds']:
        ax.scatter(range(len(methods)), [runs[m,s]['metrics']['residual_joint']['pair_product_mse'] for m in methods],label=f'Seed {s}')
    ax.set_xticks(range(len(methods)), methods, rotation=35, ha='right')
    ax.set_ylabel('Pair-product reconstruction MSE')
    ax.set_yscale('log')
    ax.set_title('Same residual-joint recovery, nonlinear observations')
    ax.legend()
    ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'nonlinear_comparison.png',dpi=160)
    plt.close(fig)
    print(json.dumps([r for r in tables['axes'] if r['recovery']=='residual_joint' and r['metric']=='pair_product_mse'],indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    main(p.parse_args().input)
