import unittest
import numpy as np
from world_suite import make_dataset, fit_probes, probe_scores
from worlds import WORLDS


class SuiteTest(unittest.TestCase):
    def test_both_sensors_every_world_whiten_and_share_states(self):
        for world in WORLDS.values():
            a, _, _ = make_dataset(world, "cross", 15, 512, 64)
            b, _, _ = make_dataset(world, "fourier", 15, 512, 64)
            for split in a:
                np.testing.assert_array_equal(a[split]["s"], b[split]["s"])
            for data in (a, b):
                y = data["train"]["y"]
                np.testing.assert_allclose(y.T@y/len(y), np.eye(y.shape[1]), atol=1e-8)

    def test_probe_uses_train_assignment_and_coefficients(self):
        rng = np.random.default_rng(1)
        train = rng.normal(size=(1024, 3))
        u = np.column_stack([train[:, 2], train[:, 0], train[:, 1], train[:, 0]**2, train[:, 1]**2])
        probes = fit_probes(u, train)
        self.assertAlmostEqual(probe_scores(u, train, probes)["factor_r2"], 1.)
        # Test-time rematching would hide this permutation; fixed matching must fail.
        switched = u[:, [1, 0, 2, 3, 4]]
        self.assertLess(probe_scores(switched, train, probes)["factor_r2"], .1)


if __name__ == "__main__":
    unittest.main()
