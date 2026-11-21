"""Focused statistical checks for train-only preprocessing and probe selection."""

import json
import unittest

import numpy as np

from image_probes import evaluate_probes, fit_ridge, fit_transform


class ImageProbeTests(unittest.TestCase):
    def test_transform_uses_training_distribution(self):
        rng = np.random.default_rng(3)
        train = rng.normal(size=(1000, 4)) * [0.1, 1, 2, 4] + [1, 2, 3, 4]
        transformed = fit_transform(train, 'whitened')
        np.testing.assert_allclose(transformed.apply(train).mean(axis=0), 0, atol=1e-12)
        covariance = transformed.apply(train).T @ transformed.apply(train) / len(train)
        np.testing.assert_allclose(covariance, np.eye(4), atol=1e-10)
        # The held-out shift must remain visible. Centering/whitening the held-out
        # distribution itself would erase this distribution shift.
        shifted = train + 50
        self.assertGreater(np.linalg.norm(transformed.apply(shifted).mean(axis=0)), 20)

    def test_ridge_recovers_invertible_rescaled_features(self):
        rng = np.random.default_rng(4)
        train, val, test = [rng.normal(size=(n, 6)) for n in (200, 120, 150)]
        weights = rng.normal(size=(6, 4))
        train_y, val_y, test_y = [x @ weights + 7 for x in (train, val, test)]
        scales = np.geomspace(1e-5, 1, 6)
        transform = fit_transform(train * scales, 'standardized')
        fit = fit_ridge(transform.apply(train * scales), train_y,
                        transform.apply(val * scales), val_y,
                        transform.apply(test * scales))
        self.assertLess(np.mean((fit['test_predictions'] - test_y) ** 2), 1e-18)
        self.assertEqual(fit['selected_alpha'], [0.0] * 4)

    def test_shared_latent_probe_approaches_known_mse_floor(self):
        rng = np.random.default_rng(5)
        rho = np.asarray([0.6, 0.6, 0.2, 0.2])
        features, targets = {}, {'shared': {}}
        for split, n in [('train', 2048), ('val', 1024), ('test', 12000)]:
            s = rng.normal(size=(n, 4))
            features[split] = np.sqrt(rho) * s + np.sqrt(1-rho) * rng.normal(size=(n, 4))
            targets['shared'][split] = s
        result = evaluate_probes(features, targets, strong_count=2, train_sizes=(512, 2048))
        metrics = result['ridge']['shared']['whitened']['2048']['test']
        self.assertAlmostEqual(metrics['mse_strong'], 0.4, delta=0.025)
        self.assertAlmostEqual(metrics['mse_weak'], 0.8, delta=0.03)
        json.dumps(result, allow_nan=False)

    def test_test_targets_do_not_select_ridge(self):
        rng = np.random.default_rng(8)
        features = {split: rng.normal(size=(n, 4)) for split, n in [('train', 32), ('val', 20), ('test', 24)]}
        targets = {'view': {key: value.copy() for key, value in features.items()}}
        first = evaluate_probes(features, targets, strong_count=2, train_sizes=(32,))
        targets['view']['test'] = np.full_like(targets['view']['test'], 50)
        second = evaluate_probes(features, targets, strong_count=2, train_sizes=(32,))
        for kind in ('raw', 'standardized', 'whitened'):
            a = first['ridge']['view'][kind]['32']
            b = second['ridge']['view'][kind]['32']
            self.assertEqual(a['selected_alpha'], b['selected_alpha'])
            self.assertEqual(a['validation'], b['validation'])
            self.assertGreater(b['test']['mse_all'], a['test']['mse_all'] + 100)


if __name__ == '__main__':
    unittest.main()
