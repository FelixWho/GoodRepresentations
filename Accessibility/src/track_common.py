"""Frozen Experiment B inputs and the existing paired downstream evaluator."""
from pathlib import Path
import numpy as np
from .common import ROOT, read_json, save, sha
from .campaign import bundle, head_config
from .models import load, encode
from .reuse_confirmation import ConfirmationWorld
from .reusable import downstream, rng


def frozen_world(seed, phase='confirmation', device='cpu', quick=False):
    root = ROOT.parent / 'Accessibility/results/reuse_confirmation_v1'
    # A source snapshot may run elsewhere; historical artifacts keep their original root.
    if not root.exists():
        root = Path('/home/wg-fhu/GoodRepresentations/Accessibility/results/reuse_confirmation_v1')
    base = root / phase / 'diagnostics' / f'seed_{seed}' / 'shared'
    world = ConfirmationWorld(seed, read_json(root/'config.json'))
    cfg = head_config(quick=quick)
    cfg['budgets'] = [16,32,64,128,512,16384] if not quick else [16,32,128]
    x, z = bundle(world, cfg)
    assert sha(base/'jepa/encoder.pt') == read_json(base/'jepa/training.json')['checkpoint_sha256']
    model, _ = load(base/'jepa/encoder.pt')
    model.to(device)
    with np.load(base/'recovery/maps.npz') as maps, np.load(base/'ica_fit/ica_all.npz') as ica:
        raw = {k:(encode(model,a)-maps['mean'])@maps['whitening'] for k,a in x.items()}
        codes = dict(observations=x, jepa_raw=raw,
            jepa_dsreg={k:a@maps['dsreg']+maps['dsreg_bias'] for k,a in raw.items()},
            jepa_higher={k:a@maps['higher'] for k,a in raw.items()},
            ica={k:(a-ica['mean'])@ica['weight'] for k,a in x.items()}, oracle=z)
    provenance = {str(base/f):sha(base/f) for f in ['jepa/encoder.pt','recovery/maps.npz','ica_fit/ica_all.npz']}
    return world, codes, z, cfg, provenance


def standardize(data):
    mean = data['fit'].mean(0)
    scale = np.maximum(data['fit'].std(0),1e-6)
    return {k:(a-mean)/scale for k,a in data.items()}, dict(mean=mean,scale=scale)


def evaluate_features(out, methods, data, targets, cfg, seed, metadata):
    """Methods are already frozen; labels enter only the downstream reader."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    save(out/'frozen.json',metadata)
    noise = []
    for rep in range(cfg['noise_repetitions']):
        generator = rng(seed,f'downstream_noise_{rep}')
        noise.append([generator.normal(scale=np.sqrt(cfg['label_noise_variance']),
                     size=targets['label_train'].shape) for _ in range(2)])
    arrays, geometry, failures = {}, {}, {}
    for name, feature in methods.items():
        try:
            arrays[name], state = downstream(feature,data,targets,cfg,noise)
            geometry[name] = dict(width=state['width'],rank=state['rank'])
        except ValueError as error:
            if str(error) != 'No supported covariance directions':
                raise
            failures[name] = str(error)
    np.savez_compressed(out/'readouts.npz',**arrays)
    save(out/'complete.json',dict(budgets=cfg['budgets'],geometry=geometry,failures=failures,
         results_sha256=sha(out/'readouts.npz'),frozen_sha256=sha(out/'frozen.json')))
    return arrays
