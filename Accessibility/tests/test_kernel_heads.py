"""Kernel centers, finite expansions and observation-only fitting contracts."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.campaign import head_config
from src.kernel_heads import select_centers, univariate_kernels, fit_kernel, kernel_pair_features, random_kernel_state


class KernelContracts(unittest.TestCase):
    def test_centers_are_unlabeled_and_kernel_formulas(self):
        x = np.random.default_rng(5).normal(size=(128, 5))
        centers, bandwidth = select_centers(x)
        np.testing.assert_array_equal(centers, select_centers(x[::-1])[0])
        for kind in ('rbf', 'matern'):
            k = univariate_kernels(centers.T, centers, bandwidth, kind)
            for i in range(5):
                np.testing.assert_allclose(np.diag(k[:, i]), 1)
            self.assertTrue(np.all((k >= 0) & (k <= 1)))

    def test_only_observation_loss_fits_coefficients(self):
        torch.set_num_threads(1)
        generator = np.random.default_rng(5)
        data = {key: generator.normal(size=(128, 5)) for key in ['fit', 'validation', 'reference']}
        observations = {key: np.column_stack([a[:, 0]*a[:, 1], a[:, 2]]) for key, a in data.items()}
        cfg = head_config(quick=True)
        for kind in ('rbf', 'matern'):
            state = fit_kernel(data, observations, cfg, 5, kind, 'cpu')
            feature = kernel_pair_features(data['validation'], state)
            self.assertEqual(feature.shape, (128, 10))
            self.assertTrue(np.isfinite(feature).all())
            self.assertFalse(state['targets_used'])
            np.testing.assert_array_equal(state['centers'], select_centers(data['fit'])[0])
            fixed = random_kernel_state(data, 5, kind)
            self.assertEqual(kernel_pair_features(data['validation'], fixed).shape, (128, 10))


if __name__ == '__main__':
    unittest.main()
