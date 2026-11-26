"""Observation-only PCA and controlled dependency maps; no encoder training."""
import numpy as np
from .common import haar, seed


def fit_pca(x, dimension, block):
    """Fit and whiten top PCs on the normalization split only."""
    values = x[:, :-1] if block == 'linear_block' else x
    mean = values.mean(0)
    _, singular, vectors = np.linalg.svd(values - mean, full_matrices=False)
    if singular[dimension - 1] <= 1e-8:
        raise ValueError('PCA requires at least dimension nondegenerate components')
    weight = vectors[:dimension].T * (np.sqrt(len(x)) / singular[:dimension])
    return dict(mean=mean, weight=weight, eigenvalues=singular**2 / len(x))


def pca_transform(x, fitted, block):
    values = x[:, :-1] if block == 'linear_block' else x
    return (values - fitted['mean']) @ fitted['weight']


def dependency_matrix(dimension, layout):
    if layout == 'sparse':
        return np.vstack((np.eye(dimension), np.eye(dimension))) / np.sqrt(2)
    rng = np.random.default_rng(seed('dependency_renderer', dimension))
    return np.vstack((haar(dimension, rng), haar(dimension, rng))) / np.sqrt(2)


def dependency_observations(z, matrix, anchor, world):
    # Independent derivative polynomials prevent functional cancellation even
    # after dense mixing. Both layouts have identical block singular values.
    f = z + .1 * (z**3 - 3*z)
    t = world.anchor(z) if anchor == 'cubic' else (z + .5*(z*z - 1)) @ world.weights
    return np.column_stack((f @ matrix.T, t))
