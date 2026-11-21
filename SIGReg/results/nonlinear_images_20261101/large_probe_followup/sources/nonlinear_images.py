"""Controlled images, nonlinear CNNs, and held-out factor recovery.

This is a synthetic image experiment, not a natural-image benchmark. Every
run saves its configuration, source snapshots, initial/final encoders, and
independent evaluation. Original linear experiments are never overwritten.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')

import numpy as np
import torch
from torch import nn

from sigreg_full_matrix import empirical_sigreg, torch_quadrature


@dataclass(frozen=True)
class ImageConfig:
    d: int = 32
    batch: int = 32
    rho_strong: float = .6
    rho_weak: float = .2
    layout_seed: int = 20261101
    swap_layout: bool = False
    steps: int = 3000
    slices: int = 64
    lam: float = .05
    lr: float = .001
    min_lr_ratio: float = .01
    refresh_every: int = 100
    reference_size: int = 1024


class BlobImages:
    """32 Gaussian coordinates -> 16 nonoverlapping 8x8 blob patches.

    Mapping a coordinate through tanh and translating a Gaussian blob makes
    image formation nonlinear. Each pair of coordinates controls one blob's
    horizontal/vertical location. A fixed permutation spreads reliability
    groups over positions and axes. No labels enter the SSL loss.
    """

    def __init__(self, config):
        self.config = config
        generator = torch.Generator().manual_seed(config.layout_seed)
        order = torch.randperm(32, generator=generator)
        if config.swap_layout:
            order = (order + 16) % 32
        self.order = order
        self.rho = torch.tensor([config.rho_strong] * 16 + [config.rho_weak] * 16)
        self.grid = torch.arange(8, dtype=torch.float32)

    def render(self, x):
        shape = x.shape[:-1]
        xy = x.reshape(-1, 32)[:, self.order].reshape(-1, 16, 2)
        centers = 3.5 + 2.0 * torch.tanh(xy / 2)
        horizontal = torch.exp(-.5 * ((self.grid - centers[..., 0, None]) / .85).square())
        vertical = torch.exp(-.5 * ((self.grid - centers[..., 1, None]) / .85).square())
        patches = vertical[..., :, None] * horizontal[..., None, :]
        images = patches.reshape(-1, 4, 4, 8, 8).permute(0, 1, 3, 2, 4).reshape(-1, 1, 32, 32)
        return images.reshape(*shape, 1, 32, 32)

    def sample(self, n, generator):
        shared = torch.randn(n, 32, generator=generator)
        epsilon = torch.randn(2, n, 32, generator=generator)
        views = self.rho.sqrt() * shared + (1 - self.rho).sqrt() * epsilon
        return self.render(views), views, shared


class ImageEncoder(nn.Module):
    """All layers trainable; the returned representation has no extra projector."""

    def __init__(self, d=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(16 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, d),
        )

    def forward(self, images):
        return self.net(images)


def unit_directions(d, count, generator):
    a = torch.randn(d, count, generator=generator)
    return a / a.norm(dim=0, keepdim=True)


@torch.no_grad()
def encode(model, images, batch=256):
    return torch.cat([model(part) for part in images.split(batch)]).double().numpy()


@torch.no_grad()
def reference_directions(model, dataset, config, generator):
    # The reference batch is independent of training batches. These directions
    # are stale and detached between refreshes: an empirical algorithm, not
    # the proven population spectral objective from the linear experiment.
    images, _, _ = dataset.sample(config.reference_size, generator)
    z = encode(model, images[0])
    covariance = np.cov(z, rowvar=False, ddof=1)
    _, vectors = np.linalg.eigh(covariance)
    return torch.tensor(vectors, dtype=torch.float32)


@torch.no_grad()
def geometry_and_objective(model, dataset, config, seed, n=4096):
    rng = torch.Generator().manual_seed(seed)
    directions_rng = torch.Generator().manual_seed(seed + 1)
    quadrature = torch_quadrature(config.batch, torch.device('cpu'), torch.float32)
    zs, losses, xs = [], [], []
    for _ in range(n // config.batch):
        images, views, _ = dataset.sample(config.batch, rng)
        z = model(images.flatten(0, 1)).reshape(2, config.batch, config.d)
        a = unit_directions(config.d, 256, directions_rng)
        alignment = (z[0] - z[1]).square().mean() / 4
        regularizer = empirical_sigreg(z, a, quadrature)
        losses.append([alignment.item(), regularizer.item(),
                       (alignment + config.lam / (1-config.lam)*regularizer).item()])
        zs.append(z[0].double().numpy())
        xs.append(views.double().numpy())
    z = np.concatenate(zs)
    eigenvalues = np.linalg.eigvalsh(np.cov(z, rowvar=False)).clip(0)
    means = np.mean(losses, axis=0)
    ses = np.std(losses, axis=0, ddof=1) / len(losses)**.5
    x = np.concatenate(xs, axis=1)
    return dict(sample_count=len(z), covariance_eigenvalues=eigenvalues.tolist(),
                mean_variance=float(eigenvalues.mean()),
                participation_ratio=float(eigenvalues.sum()**2/(eigenvalues@eigenvalues + 1e-300)),
                bottom_half_variance_fraction=float(eigenvalues[:config.d//2].sum()/max(eigenvalues.sum(), 1e-300)),
                alignment_mse_over_4=float(means[0]), sigreg=float(means[1]),
                random_objective=float(means[2]),
                random_objective_at_lambda_005=float(means[0] + .05/.95*means[1]),
                minibatch_standard_errors=dict(alignment=float(ses[0]), sigreg=float(ses[1]), objective=float(ses[2])),
                view_cross_products=np.mean(x[0]*x[1], axis=0).tolist())


@torch.no_grad()
def feature_splits(model, dataset, config, seed):
    features, targets = {}, {'shared': {}, 'view': {}}
    for offset, (split, n) in enumerate([('train', 2048), ('val', 1024), ('test', 4096)]):
        rng = torch.Generator().manual_seed(seed + offset)
        images, x, s = dataset.sample(n, rng)
        features[split] = encode(model, images[0])
        targets['shared'][split] = s.double().numpy()
        targets['view'][split] = x[0].double().numpy()
    return features, targets


def source_provenance(output):
    names = ['nonlinear_images.py', 'sigreg_full_matrix.py', 'objective.py']
    if Path(__file__).with_name('image_probes.py').exists():
        names.append('image_probes.py')
    if Path(__file__).with_name('nonlinear_campaign.py').exists():
        names.append('nonlinear_campaign.py')
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}
    combined = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    snapshot = output / 'sources' / combined[:16]
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = snapshot / name
        if not target.exists():
            shutil.copyfile(Path(__file__).with_name(name), target)
    return hashes


def run(config, method, seed, output, name, warmstart=None, include_mlp=False, skip_probes=False):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / name
    destination.mkdir(exist_ok=True)
    if (destination / 'result.json').exists():
        raise FileExistsError(f'Results exist; use a fresh name: {destination}')
    hashes = source_provenance(output)
    plan = dict(config=asdict(config), method=method, seed=seed,
                warmstart=str(warmstart) if warmstart else None,
                warmstart_sha256=hashlib.sha256(warmstart.read_bytes()).hexdigest() if warmstart else None,
                include_mlp=include_mlp, skip_probes=skip_probes, source_hashes=hashes,
                versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
                device='cpu', threads=1)
    (destination / 'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    torch.manual_seed(seed)
    model = ImageEncoder(config.d)
    if warmstart:
        model.load_state_dict(torch.load(warmstart, map_location='cpu', weights_only=True))
    torch.save(model.state_dict(), destination / 'initial.pt')
    dataset = BlobImages(config)
    batch_rng = torch.Generator().manual_seed(10000 + seed + (500000 if warmstart else 0))
    direction_rng = torch.Generator().manual_seed(20000 + seed)
    ref_rng = torch.Generator().manual_seed(30000 + seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.steps,
                                                         eta_min=config.lr*config.min_lr_ratio)
    quadrature = torch_quadrature(config.batch, torch.device('cpu'), torch.float32)
    history, window = [], []
    reference_seconds = 0.
    start = time.monotonic()
    for step in range(config.steps):
        if method == 'reference' and step % config.refresh_every == 0:
            before = time.monotonic()
            axes = reference_directions(model, dataset, config, ref_rng)
            reference_seconds += time.monotonic()-before
        images, views, _ = dataset.sample(config.batch, batch_rng)
        z = model(images.flatten(0, 1)).reshape(2, config.batch, config.d)
        alignment = (z[0] - z[1]).square().mean() / 4
        if method == 'supervised':
            loss = (z-views).square().mean()
            regularizer = torch.tensor(0.)
        else:
            if method == 'reference':
                indices = torch.randint(config.d, (config.slices,), generator=direction_rng)
                a = axes[:, indices]
            else:
                a = unit_directions(config.d, config.slices, direction_rng)
            regularizer = empirical_sigreg(z, a, quadrature)
            loss = alignment + config.lam/(1-config.lam)*regularizer
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at {name} step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        window.append([alignment.item(), regularizer.item(), loss.item(), z.var(dim=1, unbiased=False).mean().item()])
        if (step + 1) % 250 == 0 or step + 1 == config.steps:
            means = np.mean(window, axis=0)
            record = dict(step=step+1, seconds=time.monotonic()-start,
                          alignment=float(means[0]), regularizer=float(means[1]),
                          training_loss=float(means[2]), mean_variance=float(means[3]))
            history.append(record)
            window=[]
            print(name, json.dumps(record), flush=True)
        if step + 1 == config.steps // 2:
            torch.save(model.state_dict(), destination/'midpoint.pt')
    training_seconds = time.monotonic()-start
    torch.save(model.state_dict(), destination/'final.pt')
    geometry = geometry_and_objective(model, dataset, config, 40000 + seed)
    features, targets = feature_splits(model, dataset, config, 50000 + 10*seed)
    arrays = {f'z_{split}': value for split, value in features.items()}
    arrays.update({f'{target}_{split}': value for target, splits in targets.items() for split,value in splits.items()})
    np.savez_compressed(destination/'evaluation_features.npz', **arrays)
    probes = None
    if not skip_probes:
        from image_probes import evaluate_probes
        probes = evaluate_probes(features, targets, seed=60000+seed, include_mlp=include_mlp,
                                 rho_strong=config.rho_strong, rho_weak=config.rho_weak)
    result = dict(**plan, history=history, training_seconds=training_seconds,
                  reference_seconds=reference_seconds, geometry=geometry, probes=probes,
                  parameter_count=sum(p.numel() for p in model.parameters()))
    (destination/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(name, 'COMPLETE', json.dumps(geometry), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('SIGReg/results/nonlinear_images_20261101'))
    parser.add_argument('--name', required=True)
    parser.add_argument('--method', choices=['random','reference','supervised'], default='random')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lam', type=float, default=.05)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--slices', type=int, default=64)
    parser.add_argument('--rho-weak', type=float, default=.2)
    parser.add_argument('--swap-layout', action='store_true')
    parser.add_argument('--warmstart', type=Path)
    parser.add_argument('--mlp-probe', action='store_true')
    parser.add_argument('--skip-probes', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = ImageConfig(batch=args.batch, steps=args.steps, lam=args.lam, lr=args.lr,
                         slices=args.slices, rho_weak=args.rho_weak, swap_layout=args.swap_layout)
    if config.batch<2 or config.steps<1 or not 0<config.lam<1:
        parser.error('Require batch>=2, steps>=1, and 0<lam<1')
    run(config,args.method,args.seed,args.output,args.name,args.warmstart,args.mlp_probe,args.skip_probes)


if __name__ == '__main__':
    main()
