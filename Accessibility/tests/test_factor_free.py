"""Quadratic invariance, invertible nonlinear controls, and observation-only fitting."""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.campaign import head_config
from src.factor_free import (quadratic, invertible_mixing, nonlinear_mixing,
                             quadratic_control, fit_features)


class FactorFreeContracts(unittest.TestCase):
    def test_complete_quadratics_include_squares(self):
        z = np.arange(10.).reshape(2, 5)
        feature = quadratic(z)
        self.assertEqual(feature.shape, (2, 15))
        self.assertEqual(quadratic(z, linear=True).shape, (2, 20))
        for i in range(5):
            self.assertTrue(any(np.array_equal(feature[:, j], z[:, i]**2) for j in range(15)))

    def test_linear_mixing_preserves_ols_and_norm_capped_predictions(self):
        generator = np.random.default_rng(57)
        z = {k:generator.normal(size=(512, 5)) for k in ['reference', 'label_train', 'label_validation', 'test']}
        for seed in [7, 1000, 2003]:
            mixing = invertible_mixing(seed)
            self.assertLessEqual(np.linalg.cond(mixing), 10)
            evidence = quadratic_control(z, mixing)
            for result in evidence.values():
                self.assertLess(result['quadratic_target_max_residual'], 1e-9)
                self.assertLess(result['capped_ridge_max_difference'], 1e-7)
                self.assertLessEqual(result['largest_capped_norm'], .5+1e-8)

    def test_nonlinear_control_preserves_information_but_not_quadratic_span(self):
        generator = np.random.default_rng(15)
        z = generator.normal(size=(4096, 5))
        u = nonlinear_mixing(z)
        np.testing.assert_allclose(nonlinear_mixing(u, inverse=True), z, atol=1e-14)
        design = np.column_stack((np.ones(len(u)), quadratic(u, linear=True)))
        y = z[:, 0]*z[:, 1]
        beta = np.linalg.lstsq(design[:2048], y[:2048], rcond=None)[0]
        self.assertGreater(np.mean((design[2048:]@beta-y[2048:])**2), 1e-4)

    def test_features_fit_without_factors_or_pair_labels(self):
        torch.set_num_threads(1)
        generator = np.random.default_rng(9)
        data = {k:generator.normal(size=(128, 5)) for k in ['fit', 'fit_view', 'validation', 'validation_view', 'reference']}
        observations = {k:generator.normal(size=(128, 16)) for k in data}
        with tempfile.TemporaryDirectory() as tmp:
            methods, _ = fit_features(Path(tmp), data, observations, head_config(quick=True), 1000, 'cpu')
            for name, feature in methods.items():
                result = feature(data['validation'])
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual(result.shape[1], 15 if name=='quadratic15' else 20 if name=='polynomial20' else 10)


if __name__=='__main__':
    unittest.main()
