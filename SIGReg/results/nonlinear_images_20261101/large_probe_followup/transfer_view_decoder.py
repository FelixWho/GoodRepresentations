"""Evaluate frozen view-coordinate decoders as shared-factor predictors.

This uses privileged observed-coordinate labels during decoder training and
known generator correlations. It does not refit or select any model on test data.
"""

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/'SIGReg'))

import numpy as np
import torch
from torch import nn
from image_probe_followup import (sha, describe, DATASET, BlobImages, ImageConfig,
                                 ImageEncoder, mse_metrics)
from nonlinear_images import encode


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original = json.loads((HERE/'plan.json').read_text())
    methods = ['random', 'reference', 'supervised', 'warm_random']
    plan = dict(status='exploratory diagnostic motivated by the Gaussian conditional-mean identity',
        source_sha256=sha(__file__), original_plan_sha256=sha(HERE/'plan.json'),
        extension_plan_sha256=sha(HERE/'extension_plan.json'),
        methods=methods, seeds=original['seeds'], test_count=original['sizes']['test'],
        test_seed_offset=original['data_seed_offset'],
        rule='Predict S_i as sqrt(rho_i) times the saved X_i MLP prediction',
        selection='No new fitting or model selection; use the checkpoint selected by X validation MSE',
        privilege='Decoder was trained on observed X labels and transfer uses known rho',
        inputs={})
    for method in methods:
        for seed in original['seeds']:
            name = f'{method}_seed{seed}'
            files = [DATASET/name/'final.pt', DATASET/name/'plan.json',
                     HERE/name/'mlp_view.pt', HERE/name/'transform_whitened.npz',
                     HERE/name/'result.json']
            for path in files:
                plan['inputs'][str(path.relative_to(ROOT))] = sha(path)
    plan_path = HERE/'transfer_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan, 'Transfer plan differs'
    else:
        plan_path.write_text(json.dumps(plan, indent=2)+'\n')
    results = []
    for method in methods:
        for seed in original['seeds']:
            name = f'{method}_seed{seed}'
            run = json.loads((HERE/name/'result.json').read_text())
            config = ImageConfig(**run['config'])
            encoder = ImageEncoder(config.d)
            encoder.load_state_dict(torch.load(DATASET/name/'final.pt', weights_only=True, map_location='cpu'))
            encoder.eval()
            dataset = BlobImages(config)
            rng = torch.Generator().manual_seed(original['data_seed_offset']+10*seed+2)
            images, views, shared = dataset.sample(original['sizes']['test'], rng)
            features = encode(encoder, images[0])
            transform = np.load(HERE/name/'transform_whitened.npz')
            white = (features-transform['mean']) @ transform['matrix']
            decoder = nn.Sequential(nn.Linear(config.d,128), nn.SiLU(),
                                    nn.Linear(128,128), nn.SiLU(), nn.Linear(128,32))
            decoder.load_state_dict(torch.load(HERE/name/'mlp_view.pt', weights_only=True, map_location='cpu'))
            decoder.eval()
            with torch.no_grad():
                pred_x = decoder(torch.tensor(white, dtype=torch.float32)).numpy().astype(float)
            pred_x += np.asarray(run['probes']['view']['mlp_whitened']['target_mean'])
            x_metrics = mse_metrics(pred_x, views[0].double().numpy(), 16, 'view')
            np.testing.assert_allclose(x_metrics['mse_per_factor'],
                run['probes']['view']['mlp_whitened']['test']['mse_per_factor'], rtol=1e-10, atol=1e-10)
            rho = np.r_[np.full(16, config.rho_strong), np.full(16, config.rho_weak)]
            shared_metrics = mse_metrics(pred_x*np.sqrt(rho), shared.double().numpy(), 16, 'shared')
            expected_proxy = 1-rho+rho*np.asarray(x_metrics['mse_per_factor'])
            results.append(dict(method=method, seed=seed, test=shared_metrics,
                x_decoder_test=x_metrics,
                direct_shared_decoder_test=run['probes']['shared']['mlp_whitened']['test'],
                population_identity_applied_to_empirical_x_mse=dict(
                    strong=float(expected_proxy[:16].mean()), weak=float(expected_proxy[16:].mean())),
                identity_note='The population identity need not equal a finite-test measurement exactly'))
    summary = dict(by_method=[], paired=[])
    for method in methods:
        selected = [row for row in results if row['method'] == method]
        summary['by_method'].append(dict(method=method,
            **{group: describe([row['test'][group] for row in selected])
               for group in ['mse_strong', 'mse_weak']}))
    for a,b in [('random','reference'),('warm_random','supervised')]:
        diffs = []
        for seed in original['seeds']:
            pair = {row['method']: row['test'] for row in results if row['seed'] == seed}
            diffs.append({g: pair[a][g]-pair[b][g] for g in ['mse_strong','mse_weak']})
        summary['paired'].append(dict(comparison=f'{a}_minus_{b}',
            **{g: describe([row[g] for row in diffs]) for g in ['mse_strong','mse_weak']}))
    (HERE/'transfer_results.json').write_text(json.dumps(dict(runs=results,summary=summary),indent=2)+'\n')
    lines = ['# Recovering shared factors through an observed-coordinate decoder', '',
        '**This diagnostic demonstrates additional recoverable signal.** The '
        'already-trained observed-coordinate MLP predicts X from the frozen '
        'representation. Multiplying each output by the known square root of '
        'its cross-view correlation gives a shared-factor S prediction. No '
        'new training or test-based checkpoint selection occurs.', '',
        '**Privileged supervision:** these decoders use X labels, not only S labels, '
        'during fitting; transfer also uses the known generator correlations. '
        'This is a recoverability diagnostic, not an equivalent label-budget '
        'comparison against a downstream task that supplies only S labels.', '',
        r'The Gaussian generator gives $\mathbb{E}[S_i\mid X]=\sqrt{\rho_i}X_i$. '
        r'For any fixed decoder $\widehat X_i(Z)$, independence of the conditional '
        'residual implies the population identity', '',
        '$$',
        r'\mathbb{E}(S_i-\sqrt{\rho_i}\widehat X_i)^2',
        r'=1-\rho_i+\rho_i\,\mathbb{E}(X_i-\widehat X_i)^2.',
        '$$', '',
        'The table uses **directly measured shared-factor test MSE**, not substitution '
        'of finite-test X errors into that identity. Finite-test cross terms need '
        'not vanish exactly. All methods share the same 8,192 test objects per '
        'seed and the original 16,384-fitting / 4,096-validation protocol.', '',
        '| Frozen encoder | Strong S test MSE | Weak S test MSE |',
        '|---|---:|---:|']
    for row in summary['by_method']:
        lines.append(f"| {row['method']} | {row['mse_strong']['mean']:.6f} | {row['mse_weak']['mean']:.6f} |")
    lines += ['', '| Paired comparison | Weak S MSE difference | 95% paired t CI |',
              '|---|---:|---|']
    for row in summary['paired']:
        d=row['mse_weak']
        lines.append(f"| {row['comparison']} | {d['mean']:.6f} | [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}] |")
    lines += ['', 'Lower MSE is better. The original-coordinate Bayes references '
        'are 0.4 (strong) and 0.8 (weak); predicting the known mean gives '
        'population MSE 1. Results average three paired seeds, so intervals '
        'have only two degrees of freedom. The learned X probes often selected '
        'late training epochs; their capacity and convergence are not exhausted. '
        'A remaining gap does not prove irreversible information loss.', '',
        '[transfer_plan.json](transfer_plan.json) was saved before evaluating this '
        'diagnostic. [transfer_results.json](transfer_results.json) contains all '
        'per-factor test errors and exact reproduction checks against the original '
        'X-decoder test errors. Reproduce from the repository root:', '',
        '```bash',
        '.venv/bin/python SIGReg/results/nonlinear_images_20261101/large_probe_followup/transfer_view_decoder.py',
        '```', '']
    (HERE/'TRANSFER_REPORT.md').write_text('\n'.join(lines))
    for filename in ['REPORT.md','EXTENSION_REPORT.md']:
        path=HERE/filename
        text=path.read_text()
        if '[Transferred X decoder]' not in text:
            text += '\n[Transferred X decoder](TRANSFER_REPORT.md) uses privileged X labels '
            text += 'and known correlations to measure additional shared-factor recoverability '
            text += 'without any new training.\n'
            path.write_text(text)
    for path, expected in plan['inputs'].items():
        assert sha(ROOT/path)==expected, path
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
