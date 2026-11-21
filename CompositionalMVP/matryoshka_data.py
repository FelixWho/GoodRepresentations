"""Frozen complete-observation worlds. Latent metadata is evaluator-only.

No renderer output is split into model inputs, and training_inputs returns only x.
The held-out rectangle permits sign-flip quartets wholly outside source support.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np

FAMILIES = ('mixed_image', 'objects_image', 'nonlinear_vector', 'additive_image')
SPEC = {
    'version': 1, 'families': list(FAMILIES), 'training_size': 32768,
    'primitive_fit_size': 4096, 'assignment_size': 2048, 'compound_fit_size': 4096,
    'test_families_per_stratum': 256, 'donor_contexts': 8, 'noise_repeats': 16,
    'source_counts': [8, 10], 'larger_count': 12, 'image_shape': [32, 32, 3],
    'vector_width': 256, 'standard_deviation_floor': 0.05,
    'attribute_support': [[-1.0, -0.75], [0.75, 1.0]],
    'heldout_rectangle': 'abs(a[0]) < .875 AND abs(a[1]) >= .875',
    'source_rule': 'reject heldout rectangle; every scalar marginal remains represented',
    'new_combinations_rule': 'require heldout rectangle; sign flips preserve membership',
    'nuisance': 'four independent uniform[-1,1] numbers; context stratum magnitude 1.5',
    'split_seeds': {'train': 11001, 'primitive_fit': 22001, 'assignment': 33001,
                    'compound_fit': 44001, 'new_combinations': 55001,
                    'contexts': 66001, 'larger_count': 77001},
    'renderer_seeds': {'mixed_image': 181, 'objects_image': 182,
                       'nonlinear_vector': 183, 'additive_image': 184},
    'render_equations': {
        'mixed_image': '.5 + .45 * [a_1..a_12,1.25*q_7,.2*n_4] @ Q.T / max_row_abs_sum(Q*feature_bounds)',
        'additive_image': '.5 + .45 * [a_1..a_12,.2*n_4] @ Q.T / max_row_abs_sum(Q*feature_bounds)',
        'nonlinear_vector': 'sigmoid(3*[a_1..a_12,1.25*q_7,.2*n_4] @ Q.T)',
        'objects_image': '.5 + .44 * sum(a_i*localized_object_template_i + .8*q_j*relation_template_j + .12*n_k*texture_k)/fixed_global_abs_sum_bound; bilinear whole-frame translation by nuisance[0:2]',
    },
    'relation_order': ['A', 'B', 'C1', 'C2', 'C', 'P', 'G'],
    'semantics': {'A': [0,1], 'B': [2,3], 'C1': [4,5], 'C2': [6,7],
                  'C': [4,5,6,7], 'P': [0,1,2,3], 'G': list(range(8))},
    'configuration_identity': 'factor tuple including count; independent continuous draws in separately seeded splits',
    'no_semantic_training_inputs': True,
}


@dataclass
class ObservationBatch:
    x: np.ndarray
    factors: np.ndarray
    counts: np.ndarray
    nuisance: np.ndarray

    def __len__(self):
        return len(self.x)


def stable_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'little') % (2**32)


def heldout(factors):
    return (np.abs(factors[:, 0]) < .875) & (np.abs(factors[:, 1]) >= .875)


def semantic_values(factors):
    return {k: np.prod(factors[:, ids], axis=1) for k, ids in SPEC['semantics'].items()}


def sample_metadata(n, seed, support='source', factor_count=None, nuisance_scale=1.0):
    rng = np.random.default_rng(seed)
    accepted = []
    remaining = n
    while remaining:
        a = rng.uniform(.75, 1., size=(max(remaining * 2, 32), 12))
        a *= rng.choice(np.array([-1., 1.]), size=a.shape)
        if support == 'source':
            a = a[~heldout(a)]
        elif support == 'new_combinations':
            a = a[heldout(a)]
        elif support != 'unrestricted':
            raise ValueError(support)
        a = a[:remaining]
        accepted.append(a)
        remaining -= len(a)
    factors = np.concatenate(accepted)
    counts = (rng.choice([8, 10], n) if factor_count is None
              else np.full(n, factor_count, dtype=np.int64))
    factors[np.arange(12)[None, :] >= counts[:, None]] = 0.
    nuisance = rng.uniform(-nuisance_scale, nuisance_scale, size=(n, 4))
    return factors, counts, nuisance


@lru_cache(None)
def _orthogonal_basis(family):
    width = 256 if family == 'nonlinear_vector' else 3072
    cols = 16 if family == 'additive_image' else 23
    rng = np.random.default_rng(SPEC['renderer_seeds'][family])
    q, _ = np.linalg.qr(rng.standard_normal((width, cols)))
    # Fix QR sign ambiguity in the file-level renderer definition.
    q *= np.where(q[0] < 0., -1., 1.)
    return q


@lru_cache(None)
def _object_basis():
    yy, xx = np.mgrid[0:32, 0:32].astype(float)
    centers = [(4. + 7.5*(i % 4), 5. + 10.5*(i // 4)) for i in range(12)]
    colors = np.array([[1., -.25, -.45], [-.4, 1., -.2], [-.2, -.35, 1.]])
    templates = []
    for i, (cx, cy) in enumerate(centers):
        dx, dy = xx-cx, yy-cy
        # Shape and orientation visibly identify each fixed-location part.
        angle = i * np.pi / 12
        xr, yr = dx*np.cos(angle)+dy*np.sin(angle), -dx*np.sin(angle)+dy*np.cos(angle)
        shape = np.exp(-.5*((xr/1.9)**2+(yr/1.2)**2))
        templates.append(shape[..., None] * colors[i % 3])
    for j, ids in enumerate(SPEC['semantics'].values()):
        pts = np.array([centers[i] for i in ids])
        cx, cy = pts.mean(axis=0)
        # A visible relational field, not an extra label supplied to the learner.
        wave = np.cos((xx+0.7*yy)*(j+1)*np.pi/32)
        envelope = .25 + .75*np.exp(-((xx-cx)**2+(yy-cy)**2)/100.)
        templates.append(.8 * wave[..., None]*envelope[..., None]*colors[(j+1) % 3])
    for j in range(4):
        texture = np.sin((j+2)*np.pi*xx/32 + (5-j)*np.pi*yy/32)
        templates.append(.12 * texture[..., None]*np.ones(3))
    return np.stack(templates).reshape(23, -1).T


def _translate(image, shift_x, shift_y):
    """Bilinear whole-frame shift, with neutral .5 fill; never input patches."""
    n = len(image)
    yy, xx = np.mgrid[0:32, 0:32]
    sx = xx[None]-shift_x[:, None, None]
    sy = yy[None]-shift_y[:, None, None]
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    wx, wy = sx-x0, sy-y0
    out = np.zeros_like(image, dtype=np.float64)
    for dx, dy, weight in ((0,0,(1-wx)*(1-wy)), (1,0,wx*(1-wy)),
                           (0,1,(1-wx)*wy), (1,1,wx*wy)):
        xi, yi = x0+dx, y0+dy
        valid = (xi >= 0)&(xi < 32)&(yi >= 0)&(yi < 32)
        value = image[np.arange(n)[:,None,None], np.clip(yi,0,31), np.clip(xi,0,31)]
        value = np.where(valid[...,None], value, .5)
        out += weight[...,None] * value
    return out


def render(family, factors, counts, nuisance):
    if family not in FAMILIES:
        raise ValueError(family)
    factors = np.asarray(factors, dtype=np.float64)
    nuisance = np.asarray(nuisance, dtype=np.float64)
    if family == 'additive_image':
        features = np.concatenate((factors, .2*nuisance), axis=1)
    elif family == 'objects_image':
        features = np.concatenate((factors, np.stack(list(semantic_values(factors).values()),axis=1), nuisance), axis=1)
    else:
        features = np.concatenate((factors, 1.25*np.stack(list(semantic_values(factors).values()),axis=1), .2*nuisance), axis=1)
    if family == 'objects_image':
        basis = _object_basis()
        bounds = np.r_[np.ones(19), np.full(4, 1.5)]
        denom = np.max(np.abs(basis) @ bounds)
        x = .5 + .44 * (features @ basis.T)/denom
        x = _translate(x.reshape(-1,32,32,3), nuisance[:,0], nuisance[:,1]).reshape(-1,3072)
    else:
        basis = _orthogonal_basis(family)
        mixed = features @ basis.T
        if family == 'nonlinear_vector':
            x = 1./(1.+np.exp(-3.*mixed))
        else:
            bounds = (np.r_[np.ones(12), np.full(4,.3)] if family == 'additive_image'
                      else np.r_[np.ones(12), np.full(7,1.25), np.full(4,.3)])
            x = .5 + .45*mixed/np.max(np.abs(basis) @ bounds)
    return np.asarray(x, dtype=np.float32)


def generate(family, split, n, seed=None, factor_count=None):
    seed = stable_seed(family, SPEC['split_seeds'].get(split, split), seed or 0)
    support = 'new_combinations' if split == 'new_combinations' else 'source'
    if split == 'donor':
        support = 'unrestricted'
    if split == 'larger_count':
        factor_count = 12
    scale = 1.5 if split == 'contexts' else 1.
    a, count, nuisance = sample_metadata(n, seed, support, factor_count, scale)
    width = 256 if family == 'nonlinear_vector' else 3072
    x = np.empty((n, width), dtype=np.float32)
    for start in range(0, n, 256):
        end = min(start+256, n)
        x[start:end] = render(family,a[start:end],count[start:end],nuisance[start:end])
    return ObservationBatch(x, a, count, nuisance)


def training_inputs(family, n=32768, seed=0):
    """Only raw observations cross the training boundary."""
    return generate(family, 'train', n, seed).x


def build_training(family):
    x = training_inputs(family, SPEC['training_size'])
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x.std(axis=0, dtype=np.float64), .05).astype(np.float32)
    return x, mean, std
