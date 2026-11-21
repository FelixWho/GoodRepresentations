"""Tests of the controls on which the pilot's interpretation depends."""
import unittest
import numpy as np
import torch
from experiment import make_data, capacity_oracle, features_np, step, Predictor


class Controls(unittest.TestCase):
    def test_oversized_bottleneck_has_distinct_pair_features(self):
        p = Predictor(8, 6, "cross", primitives=4)
        u = torch.tensor([[1., 2., 3., 4.]])
        expected = [[1., 2., 3., 4., 2., 3., 4., 6., 8., 12.]]
        torch.testing.assert_close(p.phi(u), torch.tensor(expected))
        self.assertEqual(p(torch.zeros(5, 8))[0].shape, (5, 6))

    def test_split_and_whitening(self):
        data, _ = make_data("lorenz_cross", 2048, 512)
        for split in ("train", "val", "id"):
            s = data[split]["s"]
            self.assertFalse(np.any((s[:, 0] > 0) & (s[:, 1] > 0)))
        s = data["ood"]["s"]
        self.assertTrue(np.all((s[:, 0] > 0) & (s[:, 1] > 0)))
        y = data["train"]["y"]
        np.testing.assert_allclose(y.T@y/len(y), np.eye(6), atol=1e-10)

    def test_linear_rank_floor_is_tight(self):
        data, _ = make_data("lorenz_cross", 2048, 512)
        y = data["train"]["y"]
        _, _, vh = np.linalg.svd(y, full_matrices=False)
        lowrank = y@vh[:3].T@vh[:3]
        self.assertAlmostEqual(np.mean((y-lowrank)**2), .5, places=9)

    def test_oracle_distinguishes_sensor_families(self):
        data, _ = make_data("lorenz_cross", 2048, 512)
        self.assertLess(capacity_oracle(data, "lorenz_cross")["ood"], 1e-20)
        data, _ = make_data("lorenz_dense", 2048, 512)
        self.assertGreater(capacity_oracle(data, "lorenz_dense")["train"], .3)

    def test_one_factor_shortcut_is_exact(self):
        data, _ = make_data("one_factor", 2048, 512)
        # Distinct coordinates (a, a^2, a^4) reproduce six independent features
        # by square-free products, despite there being only ONE true factor.
        self.assertEqual(data["train"]["s"].shape[1], 1)
        self.assertLess(capacity_oracle(data, "one_factor")["ood"], 1e-17)

    def test_lorenz_rk4_equilibrium(self):
        # Physical (x,y,z)=(0,0,0) is an equilibrium.
        s = np.array([[0., 0., -25/12]])
        np.testing.assert_allclose(step(s, "lorenz_cross"), s, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
