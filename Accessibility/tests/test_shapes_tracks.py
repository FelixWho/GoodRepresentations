import inspect
import unittest
import numpy as np
from src.shapes_tracks import (LEVELS, heldout_mask, split_indices, targets,
                               fit_encoder, fit_head, evaluate)


class ShapesTests(unittest.TestCase):
    def setUp(self):
        self.indices = np.indices(LEVELS).reshape(6, -1).T

    def test_heldout_combinations_and_disjoint_ids(self):
        splits = split_indices(self.indices, 5000)
        heldout = heldout_mask(self.indices)
        seen = np.concatenate([ids for name, ids in splits.items() if name != 'heldout'])
        self.assertFalse(heldout[seen].any())
        self.assertTrue(heldout[splits['heldout']].all())
        all_ids = np.concatenate(list(splits.values()))
        self.assertEqual(len(all_ids), len(np.unique(all_ids)))
        for column, count in enumerate(LEVELS):
            self.assertEqual(len(np.unique(self.indices[~heldout, column])), count)
        self.assertEqual(heldout.sum(), len(heldout)//5)

    def test_task_normalization_and_fitting_interfaces(self):
        values = targets(self.indices)
        np.testing.assert_allclose(values.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose((values**2).mean(0), 1, atol=1e-12)
        self.assertNotIn('labels', inspect.signature(fit_encoder).parameters)
        self.assertNotIn('labels', inspect.signature(fit_head).parameters)
        self.assertNotIn('factors', inspect.signature(fit_head).parameters)

    def test_heldout_labels_cannot_select_probe(self):
        rng = np.random.default_rng(15)
        features = {k: rng.normal(size=(64, 6)) for k in ['reference', 'label_train', 'label_validation', 'iid', 'heldout']}
        labels = {k: x[:, :2]**2 for k, x in features.items()}
        first, _ = evaluate(features, labels, [16, 32], 5000)
        labels['heldout'] += 100
        second, _ = evaluate(features, labels, [16, 32], 5000)
        np.testing.assert_array_equal(first[:, :, 0], second[:, :, 0])
        self.assertTrue((second[:, :, 1] > first[:, :, 1]).all())


if __name__ == '__main__':
    unittest.main()
