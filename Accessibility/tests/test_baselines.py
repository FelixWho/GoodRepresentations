import sys
from pathlib import Path
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import fit_pca, pca_transform, dependency_matrix, dependency_observations
from src.data import World
from src.common import haar, seed


class Baselines(unittest.TestCase):
    def test_dsreg_local_jacobian_on_known_affine_map(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'CompositionalMVP'))
        from image_dsreg_adapter import _local_jacobians
        rng = np.random.default_rng(17)
        h = torch.tensor(rng.normal(size=(200, 3)), dtype=torch.float64)
        derivative = torch.tensor(rng.normal(size=(7, 3)), dtype=torch.float64)
        x = h @ derivative.T + 5.
        estimated = _local_jacobians(h, x, torch.arange(8), k=32, ridge=1e-9, chunk_size=4)
        np.testing.assert_allclose(estimated.numpy(), np.broadcast_to(derivative.numpy(), (8, 7, 3)), atol=1e-8)

    def test_dsreg_recovers_private_linear_coordinates(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'CompositionalMVP'))
        from image_dsreg_adapter import fit_from_images
        rng = np.random.default_rng(19)
        q = haar(3, rng)
        z = rng.normal(size=(512, 3))
        fit = fit_from_images(z @ q, z, 19, n_anchors=16, k=32,
                              steps=250, restarts=2, whiten_input=False)
        test = rng.normal(size=(512, 3))
        recovered = fit.transform(test @ q).numpy()
        correlation = np.corrcoef(recovered.T, test.T)[:3, 3:]
        self.assertGreater(np.min(np.max(abs(correlation), axis=1)), .99)

    def test_pca_retains_linear_block_without_latent_fit(self):
        w = World(dict(name='pca_test', rho=[.9, .5, .1], observation='nonlinear'))
        x = w.observation_pairs(4096, 'axis_normalization')[0]
        fitted = fit_pca(x, 3, 'linear_block')
        h = pca_transform(x, fitted, 'linear_block')
        np.testing.assert_allclose(h.T @ h / len(h), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(h.mean(0), 0, atol=1e-12)
        # Evaluation-only invertibility check on independent calibration/test.
        xc, zc, _ = w.evaluation_pairs(512, 'calibration')
        xt, zt, _ = w.evaluation_pairs(512, 'test')
        hc = np.column_stack((pca_transform(xc[0], fitted, 'linear_block'), np.ones(512)))
        ht = np.column_stack((pca_transform(xt[0], fitted, 'linear_block'), np.ones(512)))
        b = np.linalg.lstsq(hc, zc[0], rcond=None)[0]
        np.testing.assert_allclose(ht @ b, zt[0], atol=1e-12)

    def test_full_pca_includes_anchor(self):
        w = World(dict(name='pca_test', rho=[.9, .5, .1], observation='nonlinear'))
        x = w.observation_pairs(4096, 'axis_normalization')[0]
        fitted = fit_pca(x, 3, 'all_coordinates')
        self.assertEqual(fitted['weight'].shape, (7, 3))
        altered = x.copy()
        altered[:, -1] += 10
        self.assertGreater(np.linalg.norm(pca_transform(altered, fitted, 'all_coordinates') -
                                          pca_transform(x, fitted, 'all_coordinates')), 1)

    def test_dependency_layouts_match_scale_but_not_footprints(self):
        d = 8
        sparse, dense = [dependency_matrix(d, kind) for kind in ['sparse', 'dense']]
        for matrix in [sparse, dense]:
            np.testing.assert_allclose(matrix.T @ matrix, np.eye(d), atol=1e-14)
        self.assertTrue(np.all(np.count_nonzero(sparse, axis=1) == 1))
        self.assertTrue(np.all(abs(dense) > 1e-10))
        w = World(dict(name='dependency_test', rho=[.5]*d, observation='nonlinear'))
        z = np.random.default_rng(1).normal(size=(1024, d))
        for anchor in ['cubic', 'quadratic']:
            a, b = [dependency_observations(z, matrix, anchor, w) for matrix in [sparse, dense]]
            np.testing.assert_array_equal(a[:, -1], b[:, -1])
            np.testing.assert_allclose(np.sum(a*a, axis=1), np.sum(b*b, axis=1), atol=1e-12)

    def test_sparse_quadratic_anchor_has_no_cubic_signal(self):
        # Population Hermite-3 coefficients vanish under Gaussian quadrature.
        from numpy.polynomial.hermite import hermgauss
        from src.moments import hermite3
        x, weight = hermgauss(8)
        z = np.array(np.meshgrid(x, x)).reshape(2, -1).T * np.sqrt(2)
        weight = np.outer(weight, weight).ravel() / np.pi
        w = World(dict(name='quadrature', rho=[.5]*2, observation='nonlinear'))
        obs = dependency_observations(z, dependency_matrix(2, 'sparse'), 'quadratic', w)
        q = haar(2, np.random.default_rng(seed('quadrature')))
        np.testing.assert_allclose(hermite3(z @ q, obs[:, -1]*weight*len(z)), 0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
