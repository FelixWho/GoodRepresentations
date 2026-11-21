"""Exploratory larger-data decoders of frozen nonlinear image encoders.

No encoder is trained or changed. This follows an initial observed probe gap,
so it is explicitly an exploratory sensitivity analysis, not a pre-registered
confirmation. Data splits, models and selection rules are frozen before results.
"""

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import torch
from torch import nn
from scipy.stats import t as student_t

from nonlinear_images import BlobImages, ImageConfig, ImageEncoder, encode
from image_probes import fit_transform, fit_ridge, mse_metrics


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT/'SIGReg/results/nonlinear_images_20261101'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_mlp(train_x, train_y, val_x, val_y, test_x, *, seed, epochs):
    """Test labels are not accepted, and only validation MSE selects a state."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(train_x.shape[1], 128), nn.SiLU(),
                              nn.Linear(128, 128), nn.SiLU(),
                              nn.Linear(128, train_y.shape[1]))
    target_mean = train_y.mean(axis=0)
    tx = torch.as_tensor(train_x, dtype=torch.float32)
    ty = torch.as_tensor(train_y-target_mean, dtype=torch.float32)
    vx = torch.as_tensor(val_x, dtype=torch.float32)
    vy = torch.as_tensor(val_y-target_mean, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                          eta_min=.0001)
    rng = torch.Generator().manual_seed(seed+10000)
    best_loss, best_epoch, best_state = float('inf'), None, None
    history = []
    start = time.monotonic()
    for epoch in range(epochs+1):
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                per_factor = (model(vx)-vy).square().mean(dim=0)
                loss = float(per_factor.mean())
            history.append(dict(epoch=epoch, validation_mse=loss,
                                strong=float(per_factor[:16].mean()),
                                weak=float(per_factor[16:].mean())))
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
                best_state = {name: value.detach().clone()
                              for name, value in model.state_dict().items()}
        if epoch == epochs:
            break
        model.train()
        for indices in torch.randperm(len(tx), generator=rng).split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(tx[indices])-ty[indices]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite MLP training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
        scheduler.step()
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_predictions = model(vx).numpy().astype(float)+target_mean
        test_predictions = model(torch.as_tensor(test_x, dtype=torch.float32)).numpy().astype(float)+target_mean
    return dict(val_predictions=val_predictions, test_predictions=test_predictions,
                selected_epoch=best_epoch, best_validation_mse=best_loss,
                history=history, seconds=time.monotonic()-start,
                state_dict=best_state, target_mean=target_mean.tolist())


@torch.no_grad()
def collect_features(model, dataset, sizes, seed):
    features, targets = {}, {'shared': {}, 'view': {}}
    for split_index, (split, count) in enumerate(sizes.items()):
        rng = torch.Generator().manual_seed(seed+split_index)
        images, x, shared = dataset.sample(count, rng)
        features[split] = encode(model, images[0])
        targets['shared'][split] = shared.double().numpy()
        targets['view'][split] = x[0].double().numpy()
    return features, targets


def describe(values):
    a = np.asarray(values)
    sd = float(a.std(ddof=1))
    half = float(student_t.ppf(.975, len(a)-1)*sd/len(a)**.5)
    return dict(mean=float(a.mean()), sd=sd, ci95=[float(a.mean()-half), float(a.mean()+half)],
                values=a.tolist(), seeds=len(a))


def summary_and_report(output, results, plan):
    summary = dict(by_method=[], paired_random_minus_reference=[])
    for probe in ('ridge_raw', 'ridge_whitened', 'mlp_whitened'):
        for target in ('shared', 'view'):
            for method in ('random', 'reference', 'supervised'):
                selected = [row['probes'][target][probe]['test']
                            for row in results if row['method'] == method]
                summary['by_method'].append(dict(probe=probe, target=target, method=method,
                    **{key: describe([row[key] for row in selected])
                       for key in ('mse_all', 'mse_strong', 'mse_weak')}))
            differences = []
            for seed in plan['seeds']:
                pair = {row['method']: row['probes'][target][probe]['test']
                        for row in results if row['seed'] == seed}
                differences.append({key: pair['random'][key]-pair['reference'][key]
                                    for key in ('mse_all', 'mse_strong', 'mse_weak')})
            summary['paired_random_minus_reference'].append(dict(probe=probe, target=target,
                **{key: describe([row[key] for row in differences])
                   for key in ('mse_all', 'mse_strong', 'mse_weak')}))
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = ['# Larger-probe follow-up on frozen image encoders', '',
        '**Exploratory sensitivity analysis.** This follow-up was designed after seeing '
        'weak-factor recovery gaps with smaller probes. All nine existing CNNs remain '
        'frozen; only downstream decoders are fitted.', '',
        '## Protocol', '',
        '- Three paired encoder seeds (1, 2, 3), methods: uniform random slices, '
        'empirical reference-eigendirection slices, and supervised-coordinate control.',
        '- Fresh 16,384 fitting objects, 4,096 validation objects, and 8,192 test objects; '
        'data are matched across the three methods within each seed.',
        '- Targets are the 32 shared Gaussian factors S and, separately, the 32 observed '
        'coordinates X that were rendered into each input image. The first 16 are '
        'stronger and the last 16 weaker across views.',
        '- Raw/global-scaled and train-only-whitened ridge: one validation-selected '
        'penalty per target coordinate.',
        '- Nonlinear probes: two hidden layers of 128 SiLU units, whitened features, '
        '200 epochs, batch 512, Adam with learning rate 0.001 decaying to 0.0001, '
        'weight decay 0.0001, gradient clipping at 10. Separate networks predict S and X.',
        '- MLP weights are selected by overall validation MSE every five epochs. '
        'Test labels are used only after the checkpoint has been selected.',
        '- All preprocessing uses fitting features only. No representation noise is added.', '',
        '**Metric:** MSE averages squared prediction error over held-out objects and '
        'factors in the stated group. Lower is better. Predicting the known zero mean '
        'has population MSE 1 for either target. Given the original observed X, the '
        'Bayes MSE for S is 0.4 (strong) and 0.8 (weak); predicting X from X has MSE 0. '
        'These are coordinate-information references, not claims that a given image '
        'encoder or probe attains them.', '',
        '## Weak-factor test MSE', '',
        '| Target | Probe | Uniform slices | Reference slices | Supervised control | Paired uniform − reference (95% CI) |',
        '|---|---|---:|---:|---:|---|']
    for target in ('shared', 'view'):
        for probe in ('ridge_raw', 'ridge_whitened', 'mlp_whitened'):
            rows = {row['method']: row for row in summary['by_method']
                    if row['target'] == target and row['probe'] == probe}
            difference = next(row['mse_weak'] for row in summary['paired_random_minus_reference']
                              if row['target'] == target and row['probe'] == probe)
            lines.append(f"| {target} | {probe} | {rows['random']['mse_weak']['mean']:.6f} | "
                         f"{rows['reference']['mse_weak']['mean']:.6f} | {rows['supervised']['mse_weak']['mean']:.6f} | "
                         f"{difference['mean']:.6f} [{difference['ci95'][0]:.6f}, {difference['ci95'][1]:.6f}] |")
    lines += ['', 'Values are means over three paired encoder/data seeds. Intervals are '
        '95% paired t intervals over those seeds (two degrees of freedom), so they '
        'are exploratory and should not be treated as broad generalization guarantees.', '',
        'A remaining probe gap means these specified, more data-rich decoders recover '
        'less of the target. Failure of ridge or an MLP does not prove that the '
        'representation contains no recoverable information; a different decoder '
        'might still succeed. The supervised control changes the training objective '
        'and uses coordinate labels, so it is a capacity check, not a fair SSL method.', '',
        '## Reproduction and provenance', '', 'From the repository root:', '', '```bash',
        '.venv/bin/python SIGReg/image_probe_followup.py', '```', '',
        '[plan.json](plan.json) was written before the follow-up results and records '
        'all settings and source/checkpoint hashes. Source snapshots, selected MLP '
        'weights, train-only transforms, per-factor metrics, validation histories, '
        'and every run result are saved. [summary.json](summary.json) includes '
        'strong-factor errors and all paired values. No pretrained encoder file is '
        'modified.', '']
    (output/'REPORT.md').write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DATASET/'large_probe_followup')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sizes = dict(train=16384, val=4096, test=8192)
    alphas = np.r_[0, np.logspace(-10, 3, 27)]
    sources = ['image_probe_followup.py', 'nonlinear_images.py', 'image_probes.py',
               'sigreg_full_matrix.py', 'objective.py']
    plan = dict(status='exploratory follow-up after initial probe results',
                seeds=[1, 2, 3], methods=['random', 'reference', 'supervised'],
                sizes=sizes, targets=['shared', 'view'], preprocessing=['raw', 'whitened'],
                ridge_alphas=alphas.tolist(),
                mlp=dict(hidden=[128, 128], activation='SiLU', epochs=200,
                         batch_size=512, learning_rate=.001, min_learning_rate=.0001,
                         weight_decay=.0001, gradient_clip=10, validation_every=5,
                         selection='overall validation MSE', targets=['shared', 'view']),
                data_seed_offset=961000, mlp_seed_offset=971000,
                source_hashes={name: sha(Path(__file__).with_name(name)) for name in sources},
                versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
                device='cpu', threads=1, checkpoints={})
    for seed in plan['seeds']:
        for method in plan['methods']:
            run = DATASET/f'{method}_seed{seed}'
            for name in ('final.pt', 'plan.json'):
                path = run/name
                plan['checkpoints'][str(path.relative_to(ROOT))] = sha(path)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output/'plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise RuntimeError('Existing plan differs. Choose a fresh output directory.')
    else:
        plan_path.write_text(json.dumps(plan, indent=2)+'\n')
    source_output = args.output/'sources'
    source_output.mkdir(exist_ok=True)
    for name in sources:
        dest = source_output/name
        if not dest.exists():
            shutil.copyfile(Path(__file__).with_name(name), dest)
        assert sha(dest) == plan['source_hashes'][name]
    results = []
    for seed in plan['seeds']:
        for method in plan['methods']:
            name = f'{method}_seed{seed}'
            output = args.output/name
            output.mkdir(exist_ok=True)
            result_path = output/'result.json'
            if result_path.exists():
                results.append(json.loads(result_path.read_text()))
                continue
            start = time.monotonic()
            original_plan = json.loads((DATASET/name/'plan.json').read_text())
            config = ImageConfig(**original_plan['config'])
            model = ImageEncoder(config.d)
            model.load_state_dict(torch.load(DATASET/name/'final.pt', map_location='cpu', weights_only=True))
            model.eval()
            dataset = BlobImages(config)
            features, targets = collect_features(model, dataset, sizes, plan['data_seed_offset']+10*seed)
            result = dict(method=method, seed=seed, config=original_plan['config'],
                          probes={target: {} for target in targets}, transforms={})
            for mode in plan['preprocessing']:
                transform = fit_transform(features['train'], mode)
                z = {split: transform.apply(values) for split, values in features.items()}
                result['transforms'][mode] = transform.diagnostics
                np.savez_compressed(output/f'transform_{mode}.npz', mean=transform.mean, matrix=transform.matrix)
                for target_index, (target_name, target) in enumerate(targets.items()):
                    fitted = fit_ridge(z['train'], target['train'], z['val'], target['val'],
                                       z['test'], alphas=alphas)
                    result['probes'][target_name][f'ridge_{mode}'] = dict(
                        selected_alpha=fitted['selected_alpha'], numerical_rank=fitted['numerical_rank'],
                        validation=mse_metrics(fitted['val_predictions'], target['val'], 16, target_name),
                        test=mse_metrics(fitted['test_predictions'], target['test'], 16, target_name))
                    if mode == 'whitened':
                        fitted = fit_mlp(z['train'], target['train'], z['val'], target['val'],
                                         z['test'], seed=plan['mlp_seed_offset']+10*seed+target_index,
                                         epochs=plan['mlp']['epochs'])
                        torch.save(fitted.pop('state_dict'), output/f'mlp_{target_name}.pt')
                        vp, tp = fitted.pop('val_predictions'), fitted.pop('test_predictions')
                        result['probes'][target_name]['mlp_whitened'] = dict(
                            **fitted, validation=mse_metrics(vp, target['val'], 16, target_name),
                            test=mse_metrics(tp, target['test'], 16, target_name))
                        print(name, target_name, 'MLP', round(fitted['seconds'], 2),
                              'seconds, epoch', fitted['selected_epoch'], flush=True)
            result['seconds'] = time.monotonic()-start
            result_path.write_text(json.dumps(result, indent=2)+'\n')
            results.append(result)
            print(name, 'DONE', round(result['seconds'], 2), 'seconds', flush=True)
    for path, expected in plan['checkpoints'].items():
        assert sha(ROOT/path) == expected, f'Checkpoint changed: {path}'
    summary_and_report(args.output, results, plan)
    print(args.output/'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
