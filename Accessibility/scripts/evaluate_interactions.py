"""Frozen JEPA interaction heads, one independent checkpoint/data seed per task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy
import torch
from src.common import ROOT, save, seed, sha
from src.models import load, encode
from src.nonlinear_world import NonlinearWorld
from src.interaction_heads import (PAIRS, products, fit_heads, evaluate_head,
                                   transform_dictionary, covariance_diagnostic)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def representations(u, norm, heads):
    base, p = transform_dictionary(u, norm)
    return {name: np.concatenate((base, p @ h['effective_matrix'].T), axis=-1)
            for name, h in heads.items()}


def label_readouts(train, validation, test, y, vy, target, grid):
    mean, std = train.mean(0), np.maximum(train.std(0), 1e-8)
    x, v, t = [(a-mean)/std for a in (train, validation, test)]
    ym = y.mean(0)
    c, xy = x.T @ x/len(x), x.T @ (y-ym)/len(x)
    betas = [np.linalg.pinv(c+lam*np.eye(c.shape[0]), rcond=1e-10, hermitian=True) @ xy
             for lam in grid]
    losses = np.array([np.mean((v @ b+ym-vy)**2, axis=0) for b in betas])
    choice = np.argmin(losses, axis=0)
    beta = np.column_stack([betas[j][:, k] for k, j in enumerate(choice)])
    dense = np.mean((t @ beta+ym-target)**2, axis=0)
    # Exactly one observed representation coordinate plus an intercept per task.
    coeff = xy/np.maximum(np.diag(c)[:, None], 1e-12)
    losses = np.array([np.mean((v[:, j, None]*coeff[j]+ym-vy)**2, axis=0)
                       for j in range(x.shape[1])])
    choice = np.argmin(losses, axis=0)
    one = t[:, choice]*coeff[choice, np.arange(y.shape[1])]+ym
    return dict(dense_errors=dense, one_coordinate_errors=np.mean((one-target)**2, axis=0))


def latent_evaluation(world, code, s, cfg, norm, heads):
    maximum = max(cfg['label_budgets'])
    blocks = [world.evaluation_pairs(n, 'interactions_v1_'+split, s)
              for n, split in [(maximum, 'labels_train'), (maximum, 'labels_validation'),
                               (cfg['label_test_n'], 'labels_test')]]
    codes = [code(x[0]) for x, _, _ in blocks]
    targets = [products(z[0]) for _, z, _ in blocks]
    features = [representations(u, norm, heads) for u in codes]
    rows, fingerprints = [], []
    for rep in range(cfg['label_repetitions']):
        rng = np.random.default_rng(seed('interactions_v1_label_noise', s, rep))
        noisy = [y+np.sqrt(cfg['label_noise_variance'])*rng.normal(size=y.shape) for y in targets[:2]]
        fingerprints.append(digest(*noisy, targets[2]))
        for n in cfg['label_budgets']:
            for name in heads:
                metrics = label_readouts(features[0][name][:n], features[1][name][:n],
                                         features[2][name], noisy[0][:n], noisy[1][:n],
                                         targets[2], cfg['ridge_grid'])
                rows.append(dict(method=name, budget=n, repetition=rep, **metrics))
    return rows, dict(codes=[digest(x) for x in codes], tasks=fingerprints)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/interactions.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    s = cfg['seeds'][a.index]
    out = a.output/f's{s}'
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(1)
    source = ROOT.parent/cfg['source_campaign']/'A'/f's{s}'/'jepa'
    paths = [source/'encoder.pt', source/'unlabeled_axes.npz']
    fingerprints = {f.name: sha(f) for f in paths}
    previous = json.loads((source/'complete.json').read_text())
    assert fingerprints['encoder.pt'] == previous['representation_sha256']
    assert fingerprints['unlabeled_axes.npz'] == previous['unlabeled_axes_sha256']
    model, payload = load(paths[0])
    assert payload['method'] == 'jepa' and payload['seed'] == s
    state = np.load(paths[1], allow_pickle=False)
    rotation = state[cfg['recovery']]
    assert rotation.shape == (4, 4)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(4), atol=1e-8)
    def code(x):
        return ((encode(model, x)-state['mean']) @ state['whitening']) @ rotation
    world = NonlinearWorld(cfg['world'])
    sources = [ROOT/'src/interaction_heads.py', ROOT/'scripts/evaluate_interactions.py',
               ROOT/'src/common.py', ROOT/'src/models.py', ROOT/'src/data.py',
               ROOT/'src/nonlinear_world.py', a.config.resolve(), ROOT/'docs/protocols/INTERACTION_PROTOCOL.md',
               ROOT/'slurm/interactions.slurm', ROOT/'tests/test_interactions.py']
    source_hashes = {str(f.relative_to(ROOT.parent)): sha(f) for f in sources}
    for f in sources:
        destination = out/'source_snapshot'/f.relative_to(ROOT.parent)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, destination)
    samples = {}
    data_hashes = {}
    for split, n in [('fit', cfg['fit_n']), ('selection', cfg['selection_n']),
                     ('test', cfg['test_n']), ('diagnostic', cfg['diagnostic_n'])]:
        x = world.observation_pairs(n, 'interactions_v1_'+split, s)
        u = np.stack([code(v) for v in x])
        samples[split] = u
        data_hashes[split] = dict(observations=digest(x), codes=digest(u), pairs=n)
    fit_started = time.monotonic()
    norm, heads, candidates, info = fit_heads(samples['fit'], samples['selection'],
        np.random.default_rng(seed('interaction_heads_v1', s)), cfg['coverage_margin'], cfg['regression_rcond'])
    fit_seconds = time.monotonic()-fit_started
    # Freeze every head, normalization and predictor before any latent evaluation.
    save(out/'fitted_heads.json', dict(normalization=norm, heads=heads, candidates=candidates,
                                     selection=info, latent_labels_used=False))
    frozen_sha = sha(out/'fitted_heads.json')
    tb, tp = transform_dictionary(samples['test'], norm)
    results = {name: evaluate_head(h, tb, tp, norm) for name, h in heads.items()}
    candidate_results = [evaluate_head(h, tb, tp, norm) for h in candidates]
    diagnostic = covariance_diagnostic(samples['selection'], samples['diagnostic'], norm)
    label_rows, label_hashes = latent_evaluation(world, code, s, cfg, norm, heads)
    assert sha(out/'fitted_heads.json') == frozen_sha
    assert all(sha(f) == fingerprints[f.name] for f in paths)
    assert all(sha(ROOT.parent/f) == h for f, h in source_hashes.items())
    assert all(h['matrix'].shape == (3, 6) for k, h in heads.items()
               if k not in ('base_only', 'full_expansion'))
    assert results['full_expansion']['worst_error'] < 1e-12
    save(out/'complete.json', dict(seed=s, config=cfg, methods=results,
        candidate_results=candidate_results, selection=info, covariance=diagnostic,
        label_rows=label_rows, data_hashes=data_hashes, label_hashes=label_hashes,
        source_hashes=source_hashes, checkpoint_hashes=fingerprints, fitted_heads_sha256=frozen_sha,
        fit_seconds=fit_seconds, seconds=time.monotonic()-started,
        runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                     torch=torch.__version__, job_id=os.getenv('SLURM_JOB_ID')),
        complete=True, pair_dictionary=PAIRS))
    print(json.dumps(dict(seed=s, selected=info['group_indices'], off_diagonal=diagnostic['off_diagonal_energy'],
                          seconds=time.monotonic()-started)), flush=True)


if __name__ == '__main__':
    main()
