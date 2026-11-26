#!/usr/bin/env python3
"""One bounded image pilot: freeze every unlabeled map before probing factors."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import read_json, save, sha
from src.campaign import normalize
from src.reusable import compress
from src.shapes_tracks import (PAIRS, split_indices, targets, fit_encoder, encode_images,
                               fit_head, quadratic, evaluate)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'CompositionalMVP'))
from image_dsreg_adapter import fit_from_images

DATASET = Path('/home/wg-fhu/GoodRepresentations/Accessibility/results/datasets')


def compressed_map(data, pixels, bank, width=15):
    ref = bank(data['fit'])
    additive = np.column_stack((data['fit'], np.tanh(data['fit'][:, :, None]*np.array([.5, 1., 2., 4.])).reshape(len(ref), -1)))
    weight, info = compress(ref, additive, pixels['fit'], width, 1e-7)
    return {k: bank(a)@weight for k, a in data.items()}, weight, info


def run(out, seed, phase, device, quick=False):
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    manifest = read_json(DATASET/'shapes_manifest.json')
    assert sha(DATASET/'shapes_labels.npz') == manifest['labels_sha256']
    assert sha(DATASET/'shapes_images.npy') == manifest['images_sha256']
    all_images = np.load(DATASET/'shapes_images.npy', mmap_mode='r')
    with np.load(DATASET/'shapes_labels.npz') as source:
        splits = split_indices(source['indices'], seed, quick)
        indices = {k: source['indices'][v] for k, v in splits.items()}
        ids = {k: source['image_ids'][v] for k, v in splits.items()}
    np.savez_compressed(out/'split_ids.npz', **ids)
    images = {k: all_images[v] for k, v in splits.items()}
    encoder_started = time.perf_counter()
    model, history = fit_encoder(images['ssl'], images['validation'][:512], seed, device, 2 if quick else 2000)
    encoder_seconds = time.perf_counter()-encoder_started
    torch.save(model.state_dict(), out/'encoder.pt')
    save(out/'encoder.json', dict(history=history, labels_used=False, bottleneck_dimension=6,
                                 known_factor_count_used=True, objective='.95 alignment + .05 SIGReg',
                                 augmentation='independent additive RGB sensor noise, std .03'))
    raw = {k: encode_images(model, a) for k, a in images.items() if k != 'ssl'}
    mean, white, eig = normalize(raw['fit'])
    raw = {k: (a-mean)@white for k, a in raw.items()}
    np.savez_compressed(out/'encoder_normalization.npz', mean=mean, whitening=white, eigenvalues=eig)
    pixels = {k: a.astype(float).reshape(-1, 3, 8, 4, 8, 4).mean((3, 5)).reshape(len(a), -1)/255.
              for k, a in images.items() if k != 'ssl'}
    pixel_mean = pixels['fit'].mean(0)
    pixels = {k: a-pixel_mean for k, a in pixels.items()}
    np.save(out/'pixel_mean.npy', pixel_mean)
    dsreg = fit_from_images(raw['fit'], pixels['fit'], seed, n_anchors=min(128, len(raw['fit'])),
        k=min(128, len(raw['fit'])-1), steps=2 if quick else 1000, restarts=1 if quick else 3, whiten_input=False)
    torch.save(dsreg.state_dict(), out/'dsreg.pt')
    recovered = {k: dsreg.transform(a).numpy().astype(float) for k, a in raw.items()}
    methods = dict(jepa_raw6=raw, jepa_dsreg6=recovered)
    metadata = dict(dataset=manifest, phase=phase, seed=seed, quick=quick,
        labels_used=False, targets_used=False, split_sha256=sha(out/'split_ids.npz'),
        encoder_sha256=sha(out/'encoder.pt'), factor_count_supplied=True,
        primary='projected_shared15', primary_test='heldout', comparator='fixed_selected15',
        budgets=[16, 32, 64, 128] if quick else [16, 32, 64, 128, 512],
        primary_budget=128, test_order=['iid', 'heldout'], pair_tasks=PAIRS,
        task_names=[f'factor_{i}_x_{j}' for i, j in PAIRS]+['factor_0_x_2_x_4'],
        scalar_tasks=['cosine floor hue', 'cosine wall hue', 'cosine object hue',
                      'sine scale', 'alternating categorical shape contrast', 'sine orientation'],
        task_normalization='exact mean and variance on each published finite factor grid',
        head_validation={}, training_seconds=dict(encoder=encoder_seconds, dsreg=dsreg.info['elapsed_seconds']),
        inference='descriptive Shapes3D pilot, seeds are not independent worlds')
    for name, kind, data in [('shared15', 'shared', raw), ('projected_shared15', 'projected', raw),
                             ('dsreg_shared15', 'shared', recovered), ('generic15', 'generic', raw)]:
        clock = time.perf_counter()
        methods[name], head, state = fit_head(data, pixels, kind, seed, device, 2 if quick else 1000)
        torch.save(head.state_dict(), out/f'{name}.pt')
        save(out/f'{name}.json', state)
        metadata['head_validation'][name] = min(v['validation'] for v in state['history'])
        metadata['training_seconds'][name] = time.perf_counter()-clock
    methods['fixed_tanh15'] = {k: np.column_stack([np.tanh(a[:, i])*np.tanh(a[:, j]) for i, j in PAIRS]) for k, a in raw.items()}
    def bank(a):
        q = np.tanh(a[:, :, None]*np.array([.5, 1., 2., 4.]))
        return np.concatenate([(q[:, i, :, None]*q[:, j, None, :]).reshape(len(a), 16) for i, j in PAIRS], axis=1)
    methods['fixed_bank15'], weight, info = compressed_map(raw, pixels, bank)
    np.savez_compressed(out/'fixed_bank.npz', weight=weight)
    methods['quadratic15'], weight, info = compressed_map(raw, pixels, quadratic)
    np.savez_compressed(out/'quadratic.npz', weight=weight)
    methods['quadratic21'] = {k: quadratic(a) for k, a in raw.items()}
    methods['polynomial27'] = {k: quadratic(a, linear=True) for k, a in raw.items()}
    generator = np.random.default_rng(seed)
    centers = raw['fit'][generator.choice(len(raw['fit']), min(128, len(raw['fit'])), replace=False)]
    gamma = 1/max(float(np.median(pdist(centers, 'sqeuclidean'))), 1e-6)
    kernel = lambda a: np.exp(-gamma*cdist(a, centers, 'sqeuclidean'))
    methods['kernel128'] = {k: kernel(a) for k, a in raw.items()}
    methods['kernel15'], weight, info = compressed_map(raw, pixels, kernel)
    np.savez_compressed(out/'kernel.npz', centers=centers, gamma=gamma, compact_weight=weight)
    candidates = ['fixed_tanh15', 'fixed_bank15', 'kernel15']
    for name in candidates:
        data = methods[name]
        def augmented(key):
            u = raw[key]
            additive = np.tanh(u[:, :, None]*np.array([.5, 1., 2., 4.])).reshape(len(u), -1)
            return np.column_stack((np.ones(len(u)), u, additive, data[key]))
        a = augmented('fit')
        beta = np.linalg.lstsq(a, pixels['fit'], rcond=1e-7)[0]
        error = augmented('validation')@beta-pixels['validation']
        metadata['head_validation'][name] = float(np.mean(error**2))
    selected = min(candidates, key=lambda n: (metadata['head_validation'][n], n))
    methods['fixed_selected15'] = methods[selected]
    metadata['selected_fixed'] = selected
    save(out/'frozen.json', metadata)
    # Only after the checkpoint above are factor-derived labels constructed.
    y = {k: targets(v) for k, v in indices.items() if k != 'ssl'}
    arrays, geometry, failures, rows = {}, {}, {}, []
    for name, values in methods.items():
        try:
            arrays[name], geometry[name] = evaluate(values, y, metadata['budgets'], seed)
        except ValueError as error:
            if str(error) != 'No supported covariance directions':
                raise
            failures[name] = str(error)
            continue
        for i, n in enumerate(metadata['budgets']):
            for j, test in enumerate(['iid', 'heldout']):
                rows.append(dict(method=name, budget=n, test=test, pair_mse=float(arrays[name][i, :, j, :15].mean()),
                    triple_mse=float(arrays[name][i, :, j, 15].mean()), width=geometry[name]['width'], rank=geometry[name]['rank']))
    factor_diagnostics = {}
    for name, values in [('raw', raw), ('dsreg', recovered)]:
        factor_diagnostics[name] = {}
        for test in ['iid', 'heldout']:
            correlation = np.corrcoef(values[test].T, indices[test].T)[:6, 6:]
            factor_diagnostics[name][test] = dict(absolute_correlations=np.abs(correlation),
                caveat='Shape index correlation is an ordinal diagnostic, not categorical recovery accuracy')
    np.savez_compressed(out/'readouts.npz', **arrays)
    save(out/'rows.json', rows)
    save(out/'factor_diagnostics.json', factor_diagnostics)
    save(out/'complete.json', dict(complete=True, seed=seed, phase=phase, quick=quick, budgets=metadata['budgets'],
        geometry=geometry, failures=failures, frozen_sha256=sha(out/'frozen.json'),
        results_sha256=sha(out/'readouts.npz'), seconds=time.perf_counter()-started))
    print(f'Shapes3D seed {seed}: {len(arrays)} methods complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--phase', choices=['smoke', 'confirmation'], required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    run(args.output, args.seed, args.phase, 'cpu' if args.cpu else 'cuda', args.quick)
