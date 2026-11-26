"""Small Shapes3D accessibility pilot; factor annotations never enter fitting."""
from itertools import combinations
import numpy as np
import torch
from torch import nn
from .objectives import objective
from .reusable import whitening
from .order_features import capped_ridge

PAIRS = tuple(combinations(range(6), 2))
LEVELS = (10, 10, 10, 8, 4, 15)


def factor_indices(labels):
    return np.column_stack([np.searchsorted(np.unique(labels[:, i]), labels[:, i])
                            for i in range(6)])


def heldout_mask(indices):
    """Eight of forty object-hue/shape combinations; each marginal remains seen."""
    return (indices[:, 2] + indices[:, 4]) % 5 == 0


def split_indices(indices, seed, quick=False):
    generator = np.random.default_rng(seed)
    heldout = heldout_mask(indices)
    seen = generator.permutation(np.flatnonzero(~heldout))
    sizes = dict(ssl=24000, fit=4096, reference=2048, validation=2048,
                 label_train=512, label_validation=512, iid=4096)
    if quick:
        sizes = {k: min(n, 128) for k, n in sizes.items()}
    splits, start = {}, 0
    for name, n in sizes.items():
        splits[name] = seen[start:start+n]
        start += n
        if len(splits[name]) != n:
            raise ValueError('Insufficient Shapes3D examples for disjoint splits')
    splits['heldout'] = generator.permutation(np.flatnonzero(heldout))[:128 if quick else 4096]
    return splits


def targets(indices):
    """Fixed evaluation tasks, normalized using the published factor grids."""
    scalar = []
    for i, count in enumerate(LEVELS):
        grid = np.arange(count)
        value = (np.cos(2*np.pi*grid/count) if i < 3 else
                 np.array([-1., 1., -1., 1.]) if i == 4 else
                 np.sin(np.pi*(grid/(count-1)-.5)))
        value = (value-value.mean())/value.std()
        scalar.append(value[indices[:, i]])
    q = np.column_stack(scalar)
    return np.column_stack([q[:, i]*q[:, j] for i, j in PAIRS] + [q[:, 0]*q[:, 2]*q[:, 4]])


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, 2, 1),
            nn.SiLU(), nn.Flatten(), nn.Linear(512, 64), nn.SiLU(), nn.Linear(64, 6))

    def forward(self, images):
        return self.layers(images)


def image_tensor(images, device):
    return torch.as_tensor(np.asarray(images).copy(), device=device).float()/255.


def fit_encoder(images, validation, seed, device, steps):
    torch.manual_seed(seed)
    model = ImageEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    generator = np.random.default_rng(seed)
    # Independent additive sensor noise preserves color, scale, shape and orientation.
    def views(x):
        return torch.stack([(x+.03*torch.randn_like(x)).clamp(0, 1) for _ in range(2)])
    validation = image_tensor(validation, device)
    torch.manual_seed(seed+9000)
    validation_views = views(validation)
    fixed_directions = nn.functional.normalize(torch.randn(6, 64, device=device), dim=0)
    torch.manual_seed(seed)
    best, state, history = float('inf'), None, []
    for step in range(1, steps+1):
        ids = generator.integers(len(images), size=128)
        batch = views(image_tensor(images[ids], device))
        z = model(batch.flatten(0, 1)).reshape(2, -1, 6)
        directions = nn.functional.normalize(torch.randn(6, 64, device=device), dim=0)
        loss, _, _ = objective(z, 'alignment', directions, .05)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite image encoder objective')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                vz = model(validation_views.flatten(0, 1)).reshape(2, -1, 6)
                score = float(objective(vz, 'alignment', fixed_directions, .05)[0])
            history.append(dict(step=step, validation=score))
            if score < best:
                best = score
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), history


@torch.no_grad()
def encode_images(model, images):
    device = next(model.parameters()).device
    return np.concatenate([model(image_tensor(images[i:i+512], device)).cpu().numpy()
                           for i in range(0, len(images), 512)]).astype(float)


class SharedHead(nn.Module):
    """Six coordinate functions, all fifteen products; optional learned mixing."""
    def __init__(self, kind, output):
        super().__init__()
        self.kind = kind
        self.projection = nn.Linear(6, 6, bias=False) if kind == 'projected' else nn.Identity()
        self.w = nn.Parameter(torch.randn(6, 16)*.3)
        self.b = nn.Parameter(torch.zeros(6, 16))
        self.v = nn.Parameter(torch.randn(6, 16)/4)
        self.additive_w = nn.Parameter(torch.randn(6, 16)*.3)
        self.additive_b = nn.Parameter(torch.zeros(6, 16))
        self.generic = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 15)) if kind == 'generic' else None
        self.additive = nn.Linear(6*16, output)
        self.decoder = nn.Linear(15, output)

    def scalar(self, u):
        return torch.tanh(self.projection(u)[:, :, None]*self.w+self.b)

    def raw(self, u):
        return self.generic(u) if self.generic is not None else (self.scalar(u)*self.v).sum(-1)

    def features(self, u, mean, scale):
        q = (self.raw(u)-mean)/scale
        return q if self.generic is not None else torch.stack([q[:, i]*q[:, j] for i, j in PAIRS], -1)


def fit_head(data, pixels, kind, seed, device, steps):
    torch.manual_seed(seed)
    model = SharedHead(kind, pixels['fit'].shape[1]).to(device)
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    x, y, vx, vy, reference = map(tensor, [data['fit'], pixels['fit'], data['validation'],
                                        pixels['validation'], data['reference'][:1024]])
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    best, state, history = float('inf'), None, []
    def loss(a, target):
        ref = model.raw(reference)
        h = model.features(a, ref.mean(0), torch.sqrt(ref.var(0, unbiased=False)+1e-5))
        additive = torch.tanh(a[:, :, None]*model.additive_w+model.additive_b).flatten(1)
        return (model.additive(additive)+model.decoder(h)-target).square().mean()
    for step in range(1, steps+1):
        ids = torch.randint(len(x), (128,), device=device)
        value = loss(x[ids], y[ids])
        if not torch.isfinite(value):
            raise FloatingPointError('Nonfinite image head objective')
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                score = float(loss(vx, vy))
            history.append(dict(step=step, validation=score))
            if score < best:
                best = score
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        ref = model.raw(tensor(data['reference']))
        mean, scale = ref.mean(0), torch.sqrt(ref.var(0, unbiased=False)+1e-5)
        values = {k: np.concatenate([model.features(tensor(a[i:i+512]), mean, scale).cpu().numpy()
                                     for i in range(0, len(a), 512)]).astype(float) for k, a in data.items()}
    return values, model, dict(history=history, mean=mean.cpu().numpy(), scale=scale.cpu().numpy())


def quadratic(u, linear=False):
    f = np.column_stack([u[:, i]*u[:, j] for i in range(u.shape[1]) for j in range(i, u.shape[1])])
    return np.column_stack((u, f)) if linear else f


def evaluate(features, y, budgets, seed):
    """Source-only model selection; identical noisy labels and readers for both tests."""
    mean, white, eig = whitening(features['reference'], cutoff=1e-7)
    x = {k: (a-mean)@white for k, a in features.items()}
    generator = np.random.default_rng(seed+6000)
    noise = generator.normal(0, np.sqrt(.1), size=(3, 2, len(y['label_train']), y['label_train'].shape[1]))
    result = np.empty((len(budgets), 3, 2, y['iid'].shape[1]))
    for i, n in enumerate(budgets):
        for rep in range(3):
            beta, _, _, _ = capped_ridge(x['label_train'][:n], y['label_train'][:n]+noise[rep, 0, :n],
                x['label_validation'][:n], y['label_validation'][:n]+noise[rep, 1, :n],
                [0, .0001, .001, .01, .1, 1, 10], 2.)
            for j, name in enumerate(['iid', 'heldout']):
                result[i, rep, j] = ((x[name]@beta[1:]+beta[0]-y[name])**2).mean(0)
    return result, dict(width=features['reference'].shape[1], rank=white.shape[1], eigenvalues=eig)
