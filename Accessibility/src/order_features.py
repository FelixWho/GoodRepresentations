"""Analytic Gaussian-reference dictionaries and exact fixed-span order controls."""
from itertools import combinations, product
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

PAIRS = tuple(combinations(range(5), 2))
TRIPLES = tuple(combinations(range(5), 3))
META = [(s, degrees) for order in (2, 3) for s in combinations(range(5), order)
        for degrees in product((1, 2, 3), repeat=order)]
META += [((i,), (degree,)) for i in range(5) for degree in (2, 3)]
WEIGHTS = np.array([float(len(s) == 3) for s, _ in META])


def hermite(u):
    h = [u, (u*u-1)/np.sqrt(2), (u**3-3*u)/np.sqrt(6)]
    return np.column_stack([np.prod([h[d-1][:, i] for i, d in zip(s, degrees)], axis=0)
                            for s, degrees in META])


def bounded_parameters():
    slopes = np.array([.5, 1., 2., 4.])
    density = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
    mean = np.array([quad(lambda z: 2*density(z)*np.tanh(a*z)**2, 0, np.inf,
                         epsabs=1e-12, epsrel=1e-12)[0] for a in slopes])
    blocks, eigenvalues = [], []
    for parity in ('odd', 'even'):
        def f(z):
            q = np.tanh(slopes*z)
            return q if parity == 'odd' else q*q-mean
        gram = np.array([[quad(lambda z: 2*density(z)*f(z)[i]*f(z)[j], 0, np.inf,
                               epsabs=1e-12, epsrel=1e-12)[0] for j in range(4)] for i in range(4)])
        eig, v = np.linalg.eigh(gram)
        if eig[0] <= 1e-12*eig[-1]:
            raise ValueError('Bounded Gaussian Gram needs an explicit reduced-bank decision')
        blocks.append((v/np.sqrt(eig)) @ v.T)
        eigenvalues.append(eig)
    return dict(slopes=slopes, square_mean=mean, odd_transform=blocks[0],
                even_transform=blocks[1], gram_eigenvalues=eigenvalues, tanh2_variance=mean[2])


def features(u, bank, params):
    if bank == 'hermite':
        return hermite(u)
    if bank == 'tanh':
        q = np.tanh(2*u)/np.sqrt(params['tanh2_variance'])
        return np.column_stack([q[:, i]*q[:, j] for i, j in PAIRS])
    q = np.tanh(u[:, :, None]*params['slopes'])
    uni = np.concatenate((q @ params['odd_transform'],
                          (q*q-params['square_mean']) @ params['even_transform']), axis=2)
    return np.concatenate([(uni[:, i, :, None]*uni[:, j, None, :]).reshape(len(u), 64)
                           for i, j in PAIRS], axis=1)


def spectral(gram, penalty, width, weight=0.):
    matrix = (gram+gram.T)/2 + weight*np.diag(penalty)
    values, vectors = eigh(matrix, subset_by_index=[0, width-1], driver='evr')
    return vectors, values


def leakage(a, weights):
    q = (a.T*weights) @ a
    eig = np.linalg.eigvalsh((q+q.T)/2)
    return dict(eta=max(0., float(eig[-1])) if len(eig) else 0., trace=float(np.trace(q)), eigenvalues=eig)


def fit_heads(fit, validation, params, cfg, rng):
    heads, selection, grams = {}, {}, {}
    base_loss = float(np.mean(np.sum((validation[0]-validation[1])**2, axis=1)))
    def add(name, bank, a, extra=None):
        diag = leakage(a, WEIGHTS) if bank == 'hermite' else dict(eta=0., trace=0., eigenvalues=np.zeros(a.shape[1]))
        score = (base_loss+np.trace(a.T @ grams[bank]['validation'] @ a))/(5+a.shape[1]) if a.shape[1] else base_loss/5
        heads[name] = dict(bank=bank, projection=a, width=a.shape[1], reference_leakage=diag,
                           validation_alignment=float(score), **(extra or {}))
    for bank in ('hermite', 'bounded', 'tanh'):
        matrices = []
        for u in (fit, validation):
            diff = features(u[0], bank, params)-features(u[1], bank, params)
            matrices.append(diff.T @ diff/len(diff))
        grams[bank] = dict(fit=matrices[0], validation=matrices[1])
    add('base', 'hermite', np.empty((370, 0)))
    raw_pair = [i for i, (s, d) in enumerate(META) if len(s)==2 and set(d)=={1}]
    raw_both = [i for i, (s, d) in enumerate(META) if len(s)>1 and set(d)=={1}]
    add('raw_pairs', 'hermite', np.eye(370)[:, raw_pair])
    add('raw_pairs_triples', 'hermite', np.eye(370)[:, raw_both])
    add('full_pairs90', 'hermite', np.eye(370)[:, :90])
    add('tanh_pairs10', 'tanh', np.eye(10))
    for width in cfg['widths']:
        for size in (360, 370):
            candidates = []
            for weight in cfg['lambda_grid']:
                a, eig = spectral(grams['hermite']['fit'][:size, :size], WEIGHTS[:size], width, weight)
                a = np.pad(a, ((0, 370-size), (0, 0)))
                name = f'h{size}_m{width}_lambda{weight:g}'
                add(name, 'hermite', a, dict(weight=weight, objective_eigenvalues=eig))
                candidates.append(name)
            eligible = [n for n in candidates if heads[n]['reference_leakage']['eta']<=cfg['leakage_target']]
            selection[f'h{size}_m{width}'] = min(eligible, key=lambda n:(heads[n]['validation_alignment'], -heads[n]['weight'])) if eligible else None
        a, _ = spectral(grams['hermite']['fit'][:90, :90], np.zeros(90), width)
        add(f'hard_m{width}', 'hermite', np.pad(a, ((0, 280), (0, 0))))
        a = np.linalg.qr(rng.normal(size=(90, width)))[0]
        add(f'pair_random_m{width}', 'hermite', np.pad(a, ((0, 280), (0, 0))))
        a, _ = spectral(grams['bounded']['fit'], np.zeros(640), width)
        add(f'bounded_spectral_m{width}', 'bounded', a)
        add(f'bounded_random_m{width}', 'bounded', np.linalg.qr(rng.normal(size=(640, width)))[0])
    return heads, selection, grams


def full_map(a):
    m = np.zeros((5+a.shape[0], 5+a.shape[1]))
    m[:5, :5] = np.eye(5)
    m[5:, 5:] = a
    return m


def capped_ridge(x, y, validation, vy, grid, bound):
    """Affine ridge with an exact trust-region multiplier; source validation only."""
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x-xm, y-ym
    gram, cross = xc.T @ xc/len(x), xc.T @ yc/len(x)
    eig, v = np.linalg.eigh(gram)
    eig = np.maximum(eig, 0.)
    c = v.T @ cross
    candidates, multipliers, losses = [], [], []
    for lam in grid:
        penalty = np.full(y.shape[1], lam)
        def coef(p):
            denom = eig[:, None]+p
            return np.divide(c, denom, out=np.zeros_like(c), where=denom>1e-12)
        active = np.sum(coef(penalty)**2, axis=0)>bound**2
        lo, hi = penalty.copy(), penalty+np.linalg.norm(c, axis=0)/bound+1.
        if np.any(active):
            for _ in range(45):
                mid = (lo+hi)/2
                above = np.sum(coef(mid)**2, axis=0)>bound**2
                lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        penalty = np.where(active, hi, penalty)
        beta = v @ coef(penalty)
        intercept = ym-xm @ beta
        candidates.append(np.vstack((intercept, beta)))
        multipliers.append(penalty-lam)
        losses.append(np.mean((validation @ beta+intercept-vy)**2, axis=0))
    choice = np.argmin(losses, axis=0)
    fitted = np.column_stack([candidates[j][:, k] for k, j in enumerate(choice)])
    norm = np.linalg.norm(fitted[1:], axis=0)
    assert norm.max()<=bound+1e-8
    return fitted, norm, np.array(grid)[choice], np.array(multipliers)[choice, np.arange(y.shape[1])]


def error_from_moments(beta, gram, cross, second):
    return np.maximum(0., second-2*np.sum(beta*cross, axis=0)+np.sum(beta*(gram @ beta), axis=0))
