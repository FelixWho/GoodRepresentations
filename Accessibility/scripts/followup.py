"""Paired PCA baselines and assumption controls using frozen data protocols."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.baselines import fit_pca, pca_transform, dependency_matrix, dependency_observations
from src.common import ROOT, save, seed, sha, haar
from src.data import World
from src.models import load, encode
from src.moments import recover, oracle_rotation
from recover_axes import evaluate_axes
from evaluate_probes import downstream

sys.path.insert(0, str(ROOT.parent / 'CompositionalMVP'))
from image_dsreg_adapter import fit_from_images, _local_jacobians, _upstream


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def dsreg_fits(u, x, vu, vx, s, rc, extended):
    rotations, info = {}, {}
    # This held-out pool is used for diagnostics only, never restart selection.
    g = torch.Generator().manual_seed(seed('dsreg_validation', s))
    anchors = torch.randperm(len(vu), generator=g)[:rc['dsreg_anchors']]
    jac = _local_jacobians(torch.tensor(vu, dtype=torch.float32),
                           torch.tensor(vx, dtype=torch.float32), anchors,
                           k=rc['dsreg_neighbors'], ridge=1e-3, chunk_size=64)
    budgets = {'dsreg': dict(steps=rc['dsreg_steps'], restarts=rc['dsreg_restarts']),
               'dsreg_extended': extended}
    for key, budget in budgets.items():
        fit = fit_from_images(u, x, s, n_anchors=rc['dsreg_anchors'],
                              k=rc['dsreg_neighbors'], whiten_input=False, **budget)
        rotations[key] = fit.weight.numpy().astype(float)
        info[key] = dict(fit.info, heldout_l1=float(_upstream().l1_criterion(jac, fit.rotation)))
    return rotations, info


def job(args):
    task, source, out, cfg, plan = args
    source, out = Path(source), Path(out) / task['run']
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        raise FileExistsError(f'Refusing to reuse completed run {out}')
    torch.set_num_threads(1)
    started = time.monotonic()
    w, s, rc = World(task['world']), task['seed'], cfg['recovery']
    fitted, provenance = {}, {}
    if task['kind'] == 'pca':
        normalization = w.observation_pairs(rc['preprocess_n'], 'axis_normalization', s)[0]
        fitted = fit_pca(normalization, w.d, task['block'])
        transform = lambda x: pca_transform(x, fitted, task['block'])
        sample = lambda n, split: w.observation_pairs(n, split, s)[0]
        provenance['normalization_sha256'] = digest(normalization)
    elif task['kind'] == 'learned':
        checkpoint = source / 'learned_jepa' / task['run'] / 'final.pt'
        m, _ = load(checkpoint)
        with np.load(source / 'axis_recovery' / task['run'] / 'axes.npz') as axes:
            fitted = dict(mean=axes['mean'], whitening=axes['whitening'])
        transform = lambda x: (encode(m, x) - fitted['mean']) @ fitted['whitening']
        sample = lambda n, split: w.observation_pairs(n, split, s)[0]
        provenance['checkpoint_sha256'] = sha(checkpoint)
    else:
        matrix = dependency_matrix(w.d, task['layout'])
        q = haar(w.d, np.random.default_rng(seed('dependency_code', s)))
        fitted = dict(observation_matrix=matrix, code_rotation=q)
        # This is explicitly a supplied population-normalized h=ZQ control.
        # Its generator uses Z; recovery methods only receive h and X.
        def sample(n, split):
            z = w.evaluation_pairs(n, split, s)[1][0]
            return dependency_observations(z, matrix, task['anchor'], w), z @ q

    blocks = []
    for key, split in [('n', 'axis_fit'), ('selection_n', 'axis_select'),
                       ('diagnostic_n', 'axis_diagnostic')]:
        value = sample(rc[key], split)
        x, u = value if task['kind'] == 'dependency' else (value, transform(value))
        blocks.append((x, u))
        provenance[split + '_sha256'] = digest(x, u)
        provenance[split + '_observations_sha256'] = digest(x)
    (x, u), (vx, vu), (dx, du) = blocks
    moment_start = time.monotonic()
    rotations, diagnostics = recover(u, x[:, -1], vu, vx[:, -1], du, dx[:, -1],
                                     seed('recovery', s, w.spec['name']))
    diagnostics['moment_seconds'] = time.monotonic() - moment_start
    dsrot, dsinfo = dsreg_fits(u, x, vu, vx, s, rc, plan['dsreg_extended'])
    rotations.update(dsrot)
    diagnostics.update(dsinfo)
    np.savez_compressed(out / 'unlabeled_axes.npz', **fitted, **rotations)
    frozen_hash = sha(out / 'unlabeled_axes.npz')
    save(out / 'unlabeled_fit.json', dict(task=task, provenance=provenance,
         diagnostics=diagnostics, latent_labels_used=False,
         constructed_code=task['kind'] == 'dependency'))

    # Labels become available only after all recoveries are frozen.
    evaluation = [w.evaluation_pairs(rc[key], split, s) for key, split in
                  [('preprocess_n', 'axis_evaluation_calibration'),
                   ('diagnostic_n', 'axis_evaluation_test')]]
    codes = [z[0] @ q if task['kind'] == 'dependency' else transform(x[0])
             for x, z, _ in evaluation]
    zcal, ztest = [z[0] for _, z, _ in evaluation]
    cal, test = codes
    rotations['oracle_rotation'] = oracle_rotation(cal, zcal)
    metrics = {key: evaluate_axes(cal @ r, zcal, test @ r, ztest)
               for key, r in rotations.items()}
    rows = [] if task['kind'] == 'dependency' else downstream(w, s, cfg['probes'], transform, rotations)
    if rows:
        # These records identify the entire paired task, including label noise.
        provenance['downstream'] = task_fingerprints(w, s, cfg['probes'])
    assert sha(out / 'unlabeled_axes.npz') == frozen_hash
    result = dict(task=task, metrics=metrics, rows=rows, diagnostics=diagnostics,
                  provenance=provenance, unlabeled_axes_sha256=frozen_hash,
                  orthogonal_premise_mse=float(np.mean((test @ rotations['oracle_rotation'] - ztest)**2)),
                  seconds=time.monotonic()-started)
    save(out / 'complete.json', result)
    print(json.dumps(dict(run=task['run'], seconds=result['seconds'],
                          residual_mse=metrics['residual_joint']['pair_product_mse'])), flush=True)
    return dict(run=task['run'], sha256=sha(out / 'complete.json'))


def task_fingerprints(w, s, settings):
    records = []
    n = max(settings['budgets'])
    for rep in range(settings['repetitions']):
        splits = [w.evaluation_pairs(size, 'downstream_' + split, seed(s, rep))
                  for size, split in [(n, 'train'), (n, 'val'), (settings['test_n'], 'test')]]
        rng = np.random.default_rng(seed('task', w.spec['name'], s, rep))
        i, j = rng.choice(w.d, 2, replace=False)
        sign = rng.choice([-1., 1.])
        truth = [sign*z[0, :, i]*z[0, :, j] for _, z, _ in splits]
        y, vy = truth[0] + rng.normal(size=n), truth[1] + rng.normal(size=n)
        records.append(digest(*(x[0] for x, _, _ in splits), y, vy, truth[2]))
    return records


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT / 'results/slurm_4647432')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/followup.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    cfg = json.loads((a.source / 'learned_jepa/manifest.json').read_text())['config']
    plan = json.loads(a.config.read_text())
    tasks = []
    for w in cfg['worlds']:
        if w['name'] not in plan['worlds']:
            continue
        for s in plan['seeds']:
            for block in plan['pca_blocks']:
                tasks.append(dict(kind='pca', world=w, seed=s, block=block,
                                  run=f"{w['name']}__pca_{block}__s{s}"))
            if len(w['rho']) == 8:
                tasks.append(dict(kind='learned', world=w, seed=s,
                                  run=f"{w['name']}__mlp__logdet__s{s}"))
                control_world = dict(w, name='dependency_control')
                for layout in plan['dependency_layouts']:
                    for anchor in plan['dependency_anchors']:
                        tasks.append(dict(kind='dependency', world=control_world, seed=s,
                                          layout=layout, anchor=anchor,
                                          run=f'dependency__{layout}__{anchor}__s{s}'))
    if a.output.exists():
        raise FileExistsError('Use a new output directory for each run')
    source_files = list((ROOT/'src').glob('*.py')) + list((ROOT/'scripts').glob('*.py'))
    source_files += list((ROOT/'tests').glob('*.py'))
    source_files += [a.config.resolve(), ROOT/'slurm/followup.slurm']
    source_files += [ROOT.parent/'CompositionalMVP/image_dsreg_adapter.py']
    source_files += list((ROOT.parent/'CompositionalMVP/vendor/dsreg/dsreg').glob('*.py'))
    hashes = {str(f.relative_to(ROOT.parent)): sha(f) for f in source_files}
    save(a.output/'manifest.json', dict(original_config=cfg, plan=plan, tasks=tasks,
         source=str(a.source), source_hashes=hashes, config_sha256=sha(a.config),
         environment=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__)))
    for filename in hashes:
        destination = a.output/'source_snapshot'/filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT.parent/filename, destination)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(job, [(t, str(a.source), str(a.output), cfg, plan) for t in tasks]))
    assert all(sha(ROOT.parent/f) == value for f, value in hashes.items()), 'Source changed during run'
    save(a.output/'summary.json', dict(complete=True, runs=results))
