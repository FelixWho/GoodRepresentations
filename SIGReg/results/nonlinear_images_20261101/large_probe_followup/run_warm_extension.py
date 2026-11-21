"""Identical larger-probe protocol for a separately planned warm-start extension."""

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import json
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/'SIGReg'))

import numpy as np
import torch
from image_probe_followup import (DATASET, sha, fit_mlp, collect_features, describe,
                                 ImageConfig, ImageEncoder, BlobImages, fit_transform,
                                 fit_ridge, mse_metrics)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original = json.loads((HERE/'plan.json').read_text())
    assert sha(ROOT/'SIGReg/image_probe_followup.py') == original['source_hashes']['image_probe_followup.py']
    extension = dict(reason='Exploratory extension to test the supervised-to-random warm-start recovery gap',
        original_plan_sha256=sha(HERE/'plan.json'), source_sha256=sha(__file__),
        original_source_hashes=original['source_hashes'], seeds=original['seeds'],
        method='warm_random', paired_baseline='supervised',
        protocol='Exactly the original larger-probe settings and data/MLP seeds; no retuning',
        sizes=original['sizes'], ridge_alphas=original['ridge_alphas'], mlp=original['mlp'],
        data_seed_offset=original['data_seed_offset'], mlp_seed_offset=original['mlp_seed_offset'],
        checkpoints={})
    for seed in original['seeds']:
        for method in ['warm_random', 'supervised']:
            for filename in ['final.pt', 'plan.json', 'result.json']:
                path = DATASET/f'{method}_seed{seed}'/filename
                extension['checkpoints'][str(path.relative_to(ROOT))] = sha(path)
    plan_path = HERE/'extension_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == extension, 'Extension plan differs'
    else:
        plan_path.write_text(json.dumps(extension, indent=2)+'\n')
    shutil.copyfile(__file__, HERE/'sources/run_warm_extension.py')
    results = []
    for seed in original['seeds']:
        name = f'warm_random_seed{seed}'
        output = HERE/name
        output.mkdir(exist_ok=True)
        if (output/'result.json').exists():
            results.append(json.loads((output/'result.json').read_text()))
            continue
        start = time.monotonic()
        initial = json.loads((DATASET/name/'plan.json').read_text())
        config = ImageConfig(**initial['config'])
        model = ImageEncoder(config.d)
        model.load_state_dict(torch.load(DATASET/name/'final.pt', map_location='cpu', weights_only=True))
        model.eval()
        features, targets = collect_features(model, BlobImages(config), original['sizes'],
                                             original['data_seed_offset']+10*seed)
        result = dict(method='warm_random', seed=seed, config=initial['config'],
                      probes={target: {} for target in targets}, transforms={})
        for mode in original['preprocessing']:
            transform = fit_transform(features['train'], mode)
            z = {split: transform.apply(value) for split, value in features.items()}
            result['transforms'][mode] = transform.diagnostics
            np.savez_compressed(output/f'transform_{mode}.npz', mean=transform.mean, matrix=transform.matrix)
            for index, (target_name, target) in enumerate(targets.items()):
                fitted = fit_ridge(z['train'], target['train'], z['val'], target['val'], z['test'],
                                   alphas=np.asarray(original['ridge_alphas']))
                result['probes'][target_name][f'ridge_{mode}'] = dict(
                    selected_alpha=fitted['selected_alpha'], numerical_rank=fitted['numerical_rank'],
                    validation=mse_metrics(fitted['val_predictions'], target['val'], 16, target_name),
                    test=mse_metrics(fitted['test_predictions'], target['test'], 16, target_name))
                if mode == 'whitened':
                    fitted = fit_mlp(z['train'], target['train'], z['val'], target['val'], z['test'],
                                     seed=original['mlp_seed_offset']+10*seed+index,
                                     epochs=original['mlp']['epochs'])
                    torch.save(fitted.pop('state_dict'), output/f'mlp_{target_name}.pt')
                    vp, tp = fitted.pop('val_predictions'), fitted.pop('test_predictions')
                    result['probes'][target_name]['mlp_whitened'] = dict(**fitted,
                        validation=mse_metrics(vp, target['val'], 16, target_name),
                        test=mse_metrics(tp, target['test'], 16, target_name))
                    print(name, target_name, 'MLP', round(fitted['seconds'], 2),
                          'seconds, epoch', fitted['selected_epoch'], flush=True)
        result['seconds'] = time.monotonic()-start
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        results.append(result)
        print(name, 'DONE', round(result['seconds'], 2), 'seconds', flush=True)
    summary = []
    for target in original['targets']:
        for probe in ['ridge_raw', 'ridge_whitened', 'mlp_whitened']:
            paired = []
            for warm in results:
                base = json.loads((HERE/f'supervised_seed{warm["seed"]}'/'result.json').read_text())
                wm, bm = (run['probes'][target][probe]['test'] for run in [warm, base])
                paired.append((wm, bm))
            summary.append(dict(target=target, probe=probe,
                warm={k: describe([w[k] for w, b in paired]) for k in ['mse_strong', 'mse_weak']},
                supervised={k: describe([b[k] for w, b in paired]) for k in ['mse_strong', 'mse_weak']},
                difference={k: describe([w[k]-b[k] for w, b in paired]) for k in ['mse_strong', 'mse_weak']}))
    (HERE/'extension_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = ['# Warm-start extension: larger downstream decoders', '',
        'This extension was recorded in [extension_plan.json](extension_plan.json) '
        'before evaluating the three warm-start CNNs. The original nine-model '
        'plan remains unchanged. These CNNs began from the supervised-coordinate '
        'models and then continued training with uniform-slice SIGReg. All '
        'encoders are frozen during this follow-up.', '',
        'The [larger-probe protocol](REPORT.md) is reused exactly: 16,384 fitting '
        'objects, 4,096 validation, 8,192 test; raw/whitened ridge and separate '
        '128–128 SiLU MLPs for shared factors S and observed coordinates X. '
        'Fresh data and probe initialization seeds are matched to the supervised '
        'baseline within each seed. No hyperparameter is retuned for this extension.', '',
        'All values below are **weak-factor test mean squared error (MSE)**. '
        'Lower is better. The coordinate-information Bayes references are 0.8 '
        'for S and 0 for X; predicting the known zero mean gives population MSE 1.', '',
        '| Target | Probe | Supervised before continuation | After uniform-slice continuation | Paired MSE increase (95% CI) |',
        '|---|---|---:|---:|---|']
    for row in summary:
        diff = row['difference']['mse_weak']
        lines.append(f"| {row['target']} | {row['probe']} | {row['supervised']['mse_weak']['mean']:.6f} | "
                     f"{row['warm']['mse_weak']['mean']:.6f} | {diff['mean']:.6f} "
                     f"[{diff['ci95'][0]:.6f}, {diff['ci95'][1]:.6f}] |")
    lines += ['', 'Means and paired 95% t intervals use three seeds. This remains an '
        'exploratory protocol with only two degrees of freedom for the intervals. '
        'Poor prediction by these probes does not prove irreversible information loss.', '',
        '## What larger probes recover', '',
        '| Frozen encoder | Original 2,048-label whitened ridge, weak S MSE | Larger 16,384-label whitened ridge | Larger nonlinear probe |',
        '|---|---:|---:|---:|']
    for method in ['random', 'reference', 'supervised', 'warm_random']:
        smaller, ridge, mlp = [], [], []
        for seed in original['seeds']:
            before = json.loads((DATASET/f'{method}_seed{seed}'/'result.json').read_text())
            after = json.loads((HERE/f'{method}_seed{seed}'/'result.json').read_text())
            smaller.append(before['probes']['ridge']['shared']['whitened']['2048']['test']['mse_weak'])
            ridge.append(after['probes']['shared']['ridge_whitened']['test']['mse_weak'])
            mlp.append(after['probes']['shared']['mlp_whitened']['test']['mse_weak'])
        lines.append(f'| {method} | {np.mean(smaller):.6f} | {np.mean(ridge):.6f} | {np.mean(mlp):.6f} |')
    lines += ['', 'This comparison is descriptive: the follow-up uses fresh evaluation '
        'objects and changes both the label budget and nonlinear probe architecture. '
        'Any improvement demonstrates additional recoverable signal; a remaining '
        'gap cannot establish that still stronger decoders would fail.', '',
        'Reproduce from the repository root after the main larger-probe run:', '',
        '```bash',
        '.venv/bin/python SIGReg/results/nonlinear_images_20261101/large_probe_followup/run_warm_extension.py',
        '```', '']
    (HERE/'EXTENSION_REPORT.md').write_text('\n'.join(lines))
    main_report = HERE/'REPORT.md'
    text = main_report.read_text()
    if '[Warm-start extension]' not in text:
        text += '\n[Warm-start extension](EXTENSION_REPORT.md) evaluates the three '
        text += 'supervised-to-uniform-slice CNNs with the identical larger-probe protocol '
        text += 'and compares the original smaller probes with these larger decoders.\n'
        main_report.write_text(text)
    for path, expected in extension['checkpoints'].items():
        assert sha(ROOT/path) == expected, path
    print(HERE/'EXTENSION_REPORT.md', flush=True)


if __name__ == '__main__':
    main()
