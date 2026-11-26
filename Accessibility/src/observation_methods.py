"""Unpaired observation baselines using only NumPy and SciPy."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtri
from .common import whitening


def decorrelate(w):
    values, vectors = np.linalg.eigh(w @ w.T)
    return (vectors / np.sqrt(np.maximum(values, 1e-12))) @ vectors.T @ w


def fastica(x, rng, restarts=3, steps=500, tolerance=1e-6):
    """Symmetric fixed-point FastICA, tanh contrast, unit-variance whitening.

    Restarts use an unlabeled log-cosh negentropy approximation, never recovery
    labels. All restart convergence flags are retained, including failures.
    """
    mean, white, _ = whitening(x)
    u = (x - mean) @ white
    nodes, weights = np.polynomial.hermite.hermgauss(64)
    logcosh = lambda a: np.logaddexp(a, -a) - np.log(2.)
    gaussian = np.dot(weights, logcosh(np.sqrt(2)*nodes)) / np.sqrt(np.pi)
    candidates, records = [], []
    for _ in range(restarts):
        w = decorrelate(rng.normal(size=(x.shape[1], x.shape[1])))
        for iteration in range(steps):
            v = u @ w.T
            g = np.tanh(v)
            updated = decorrelate(g.T @ u / len(u) - np.mean(1-g*g, axis=0)[:, None]*w)
            change = np.max(abs(abs(np.diag(updated @ w.T))-1))
            w = updated
            if change < tolerance:
                break
        contrast = float(np.sum((logcosh(u @ w.T).mean(0)-gaussian)**2))
        candidates.append(white @ w.T)
        records.append(dict(steps=iteration+1, converged=bool(change < tolerance),
                            last_change=float(change), contrast=contrast))
    best = int(np.argmax([r['contrast'] for r in records]))
    return mean, candidates[best], dict(restarts=records, selected_restart=best)


def fit_observation(x, dimension, method, random_seed, landmarks=256):
    rng = np.random.default_rng(random_seed)
    block = method in ['pca_block', 'ica_gaussianized']
    x = x[:, :-1] if block else x
    state = dict(mean=x.mean(0), std=np.maximum(x.std(0), 1e-8))
    x = (x-state['mean'])/state['std']
    info = dict(method=method, samples=len(x), block_boundary_supplied=block)
    if method.startswith('pca'):
        _, singular, vt = np.linalg.svd(x, full_matrices=False)
        state['weight'] = vt[:dimension].T
        info['singular_values'] = singular
    elif method == 'ica_gaussianized':
        state['ica_mean'], state['weight'], info['ica'] = fastica(x, rng)
        values = (x-state['ica_mean']) @ state['weight']
        state['order_statistics'] = np.sort(values, axis=0)
    elif method.startswith('kernel_'):
        multiplier = float(method.split('_')[1])
        reference = x[rng.choice(len(x), min(512, len(x)), replace=False)]
        gamma = multiplier/max(float(np.median(pdist(reference, 'sqeuclidean'))), 1e-8)
        centers = x[rng.choice(len(x), min(landmarks, len(x)), replace=False)]
        gram = np.exp(-gamma*cdist(centers, centers, 'sqeuclidean'))
        eig, vec = np.linalg.eigh(gram)
        keep = eig > max(eig.max()*1e-10, 1e-12)
        nystrom = vec[:, keep]/np.sqrt(eig[keep])
        features = np.exp(-gamma*cdist(x, centers, 'sqeuclidean')) @ nystrom
        mean = features.mean(0)
        centered = features-mean
        eig, vec = np.linalg.eigh(centered.T @ centered/len(x))
        principal = vec[:, -dimension:][:, ::-1]
        state.update(centers=centers, gamma=np.array(gamma), weight=nystrom @ principal,
                     offset=mean @ principal)
        info.update(gamma=gamma, landmarks=len(centers), covariance_eigenvalues=eig)
    else:
        raise ValueError(method)
    return state, info


def transform_observation(x, state, method):
    if method in ['pca_block', 'ica_gaussianized']:
        x = x[:, :-1]
    x = (x-state['mean'])/state['std']
    if method.startswith('kernel_'):
        return np.exp(-float(state['gamma'])*cdist(x, state['centers'], 'sqeuclidean')) @ state['weight']-state['offset']
    if method == 'ica_gaussianized':
        values = (x-state['ica_mean']) @ state['weight']
        reference = state['order_statistics']
        probabilities = (np.arange(len(reference))+.5)/len(reference)
        return np.column_stack([ndtri(np.interp(values[:, j], reference[:, j], probabilities))
                                for j in range(values.shape[1])])
    return x @ state['weight']
