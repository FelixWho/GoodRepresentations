"""Bounded nonlinear-world comparison; all factor labels are evaluation-only."""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.common import ROOT, save, seed, sha, whitening
from src.models import Encoder, encode, load
from src.nonlinear_world import NonlinearWorld
from src.observation_methods import fit_observation, transform_observation
from src.objectives import objective, sigreg, population_metrics
from src.moments import recover, oracle_rotation
from recover_axes import evaluate_axes
from evaluate_probes import downstream
from followup import dsreg_fits, digest, task_fingerprints


def train(folder, world, s, method, cfg):
    settings = cfg['training']
    x = world.observation_pairs(settings['pool_n'], 'pretraining_pool', s)
    flat = x.reshape(-1, x.shape[-1])
    constructor = dict(inputs=flat.shape[1], d=world.d, architecture='mlp', width=settings['width'],
                       mean=flat.mean(0), std=np.maximum(flat.std(0), 1e-6), seed=s)
    model = Encoder(**constructor).cuda()
    other = Encoder(**dict(constructor, seed=seed('cca_view1', s))).cuda() if method == 'deep_cca' else None
    torch.manual_seed(seed('decoder', s))
    width = settings['width']
    decoder = torch.nn.Sequential(torch.nn.Linear(world.d, width), torch.nn.Tanh(),
              torch.nn.Linear(width, width), torch.nn.Tanh(), torch.nn.Linear(width, flat.shape[1])).cuda()
    is_ae = method in ['autoencoder', 'gaussian_autoencoder']
    parameters = list(model.parameters()) + (list(decoder.parameters()) if is_ae else [])
    if other is not None:
        parameters += list(other.parameters())
    opt = torch.optim.AdamW(parameters, lr=settings['lr'], weight_decay=settings['weight_decay'])
    pool = torch.tensor(x, dtype=torch.float32, device='cuda')
    validation = torch.tensor(world.observation_pairs(settings['validation_n'], 'validation', s),
                              dtype=torch.float32, device='cuda')
    batches = torch.Generator().manual_seed(seed('minibatches', s))
    directions = torch.Generator().manual_seed(seed('directions', s))
    validation_dirs = torch.randn(world.d, 64, generator=torch.Generator().manual_seed(927))
    validation_dirs = (validation_dirs/validation_dirs.norm(dim=0)).cuda()

    def loss(batch, dirs, shift):
        if other is not None:
            from src.validation_design import cca_loss
            total = cca_loss(model(batch[0]), other(batch[1]), settings['cross_covariance_ridge'])
            return total, total, total.new_zeros(())
        if method == 'shuffled_jepa':
            batch = torch.stack((batch[0], torch.roll(batch[1], shifts=shift, dims=0)))
        z = model(batch)
        if not is_ae:
            return objective(z, 'logdet', dirs, settings['lambda'])
        reconstruction = (decoder(z)-(batch-model.mean)/model.std).square().mean()
        reg = sigreg(z, dirs) if method == 'gaussian_autoencoder' else z.new_zeros(())
        total = ((1-settings['lambda'])*reconstruction+settings['lambda']*reg
                 if method == 'gaussian_autoencoder' else reconstruction)
        return total, reconstruction, reg

    started = time.monotonic()
    history = []
    for step in range(settings['steps']):
        indices = torch.randint(len(pool[0]), (settings['batch'],), generator=batches).cuda()
        dirs = torch.randn(world.d, settings['slices'], generator=directions)
        dirs = (dirs/dirs.norm(dim=0)).cuda()
        total, task, reg = loss(pool[:, indices], dirs, 1+step%(settings['batch']-1))
        opt.zero_grad()
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, 10.)
        if not torch.isfinite(total) or not torch.isfinite(grad):
            raise FloatingPointError((method, s, step))
        opt.step()
        if step == 0 or (step+1)%settings['log_every'] == 0:
            with torch.no_grad():
                scores = [float(loss(validation[:, i:i+settings['batch']], validation_dirs, 1)[0])
                          for i in range(0, len(validation[0]), settings['batch'])]
            history.append(dict(step=step+1, loss=float(total.detach()), task=float(task.detach()),
                                sigreg=float(reg.detach()), gradient_norm=float(grad), validation=float(np.mean(scores))))
            save(folder/'progress.json', history)
    model.eval()
    payload = dict(constructor=constructor, state=model.state_dict(), world=world.metadata(),
                   method=method, seed=s, config=cfg, optimizer=opt.state_dict(),
                   decoder=decoder.state_dict() if is_ae else None)
    if other is not None:
        payload['second_encoder_state'] = other.state_dict()
    torch.save(payload, folder/'encoder.pt')
    info = dict(seconds=time.monotonic()-started, history=history,
                encoder_parameters=sum(p.numel() for p in model.parameters()),
                total_parameters=sum(p.numel() for p in parameters),
                checkpoint_sha256=sha(folder/'encoder.pt'), pool_observations_sha256=digest(x))
    save(folder/'fit.json', info)
    print(json.dumps(dict(trained=folder.name, seconds=info['seconds'])), flush=True)


def evaluate(args):
    folder, cfg, s, method = args
    folder = Path(folder)
    torch.set_num_threads(1)
    started = time.monotonic()
    w, rc = NonlinearWorld(cfg['worlds'][0]), cfg['recovery']
    if method in cfg['objectives']:
        m, _ = load(folder/'encoder.pt')
        transform = lambda x: encode(m, x)
        fit_info = json.loads((folder/'fit.json').read_text())
        fingerprint = sha(folder/'encoder.pt')
    else:
        pool = w.observation_pairs(cfg['training']['pool_n'], 'pretraining_pool', s)
        fit_start = time.monotonic()
        state, fit_info = fit_observation(pool.reshape(-1, pool.shape[-1]), w.d, method,
                                          seed('observation_fit', s), cfg['kernel_landmarks'])
        fit_info.update(seconds=time.monotonic()-fit_start, pool_observations_sha256=digest(pool))
        transform = lambda x: transform_observation(x, state, method)
        np.savez_compressed(folder/'observation_fit.npz', **state)
        fingerprint = sha(folder/'observation_fit.npz')
        save(folder/'fit.json', fit_info)
    normalization = w.observation_pairs(rc['preprocess_n'], 'axis_normalization', s)[0]
    mean, white, eigenvalues = whitening(transform(normalization))
    code = lambda x: (transform(x)-mean) @ white
    blocks = [w.observation_pairs(rc[key], split, s)[0] for key, split in
              [('n', 'axis_fit'), ('selection_n', 'axis_select'), ('diagnostic_n', 'axis_diagnostic')]]
    x, vx, dx = blocks
    u, vu, du = [code(x) for x in blocks]
    rotations, info = recover(u, x[:, -1], vu, vx[:, -1], du, dx[:, -1], seed('recovery', s, w.spec['name']))
    if cfg.get('evaluate_dsreg', True):
        dsrot, dsinfo = dsreg_fits(u, x, vu, vx, s, rc, cfg['dsreg_extended'])
        rotations.update(dsrot)
        info.update(dsinfo)
    np.savez_compressed(folder/'unlabeled_axes.npz', mean=mean, whitening=white, **rotations)
    frozen_hash = sha(folder/'unlabeled_axes.npz')
    save(folder/'unlabeled_fit.json', dict(diagnostics=info, latent_labels_used=False,
         representation_sha256=fingerprint, normalization_eigenvalues=eigenvalues))

    # Evaluation labels are opened only after representation and rotations freeze.
    xc, zc, _ = w.evaluation_pairs(rc['preprocess_n'], 'axis_evaluation_calibration', s)
    xt, zt, _ = w.evaluation_pairs(rc['diagnostic_n'], 'axis_evaluation_test', s)
    cal, test = code(xc[0]), code(xt[0])
    rotations['oracle_rotation'] = oracle_rotation(cal, zc[0])
    metrics = {key: evaluate_axes(cal @ r, zc[0], test @ r, zt[0]) for key, r in rotations.items()}
    probe_rows = downstream(w, s, cfg['probes'], code, rotations)
    views = w.observation_pairs(cfg['training']['test_n'], 'ssl_test', s)
    quality = population_metrics(np.stack([code(v) for v in views]), seed('fresh_slices', s))
    # An evaluation-only affine factor decoder checks the size of the shortcut removed.
    affine = np.linalg.lstsq(np.column_stack((xc[0], np.ones(len(xc[0])))), zc[0], rcond=None)[0]
    affine_error = np.mean((np.column_stack((xt[0], np.ones(len(xt[0])))) @ affine-zt[0])**2)
    assert sha(folder/'unlabeled_axes.npz') == frozen_hash
    fit_path = folder/('encoder.pt' if method in cfg['objectives'] else 'observation_fit.npz')
    assert sha(fit_path) == fingerprint
    result = dict(run=folder.name, method=method, seed=s, metrics=metrics, rows=probe_rows,
         quality_after_whitening=quality, diagnostics=info, fit=fit_info,
         representation_sha256=fingerprint, unlabeled_axes_sha256=frozen_hash,
         downstream_fingerprints=task_fingerprints(w, s, cfg['probes']),
         affine_observation_to_latent_mse=float(affine_error),
         orthogonal_premise_mse=float(np.mean((test @ rotations['oracle_rotation']-zt[0])**2)),
         evaluation_seconds=time.monotonic()-started)
    save(folder/'complete.json', result)
    print(json.dumps(dict(evaluated=folder.name, mse=metrics['residual_joint']['pair_product_mse'])), flush=True)
    return dict(run=folder.name, sha256=sha(folder/'complete.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/nonlinear_pilot.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Use a fresh output directory')
    if not torch.cuda.is_available():
        raise RuntimeError('This pilot requires its Slurm GPU allocation')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(a.config.read_text())
    files = list((ROOT/'src').glob('*.py')) + list((ROOT/'scripts').glob('*.py')) + list((ROOT/'tests').glob('*.py'))
    files += [a.config.resolve(), ROOT/'docs/protocols/NONLINEAR_PROTOCOL.md', ROOT/'slurm/nonlinear.slurm',
              ROOT.parent/'CompositionalMVP/image_dsreg_adapter.py']
    files += list((ROOT.parent/'CompositionalMVP/vendor/dsreg/dsreg').glob('*.py'))
    hashes = {str(f.relative_to(ROOT.parent)): sha(f) for f in files}
    save(a.output/'manifest.json', dict(config=cfg, source_hashes=hashes,
         job_id=os.environ.get('SLURM_JOB_ID'), gpu=torch.cuda.get_device_name(0),
         torch=torch.__version__, numpy=np.__version__, latent_labels_used_for_fit=False))
    for name in hashes:
        target = a.output/'source_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT.parent/name, target)
    tasks = []
    for s in cfg['seeds']:
        for method in cfg['objectives']+cfg['observation_methods']:
            folder = a.output/f'{method}__s{s}'
            folder.mkdir()
            tasks.append((str(folder), cfg, s, method))
            if method in cfg['objectives']:
                train(folder, NonlinearWorld(cfg['worlds'][0]), s, method, cfg)
    # Spawn clean CPU workers rather than inheriting an initialized CUDA runtime.
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn')) as pool:
        results = list(pool.map(evaluate, tasks))
    assert all(sha(ROOT.parent/f) == value for f, value in hashes.items()), 'Source changed during run'
    save(a.output/'summary.json', dict(complete=True, runs=results))
