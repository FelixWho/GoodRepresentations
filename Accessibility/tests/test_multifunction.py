"""Coverage controls and observation-only function-space recovery contracts."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.multifunction import MultiWorld, CONDITIONS, fit_spectral, population_diagnostics
from src.reusable import PAIRS


class MultifunctionContracts(unittest.TestCase):
    def test_coverage_rank_and_energy(self):
        for rank in (1, 2, 3):
            worlds = {name: MultiWorld(4000, rank, name) for name in CONDITIONS}
            self.assertGreater(np.linalg.eigvalsh(worlds['well'].coverage()).min(), .01)
            self.assertGreater(np.linalg.eigvalsh(worlds['disconnected'].coverage()).min(), .01)
            self.assertLess(np.linalg.eigvalsh(worlds['rankdef'].coverage()).min(), 1e-12)
            self.assertLess(np.linalg.eigvalsh(worlds['ill'].coverage()).min(),
                            np.linalg.eigvalsh(worlds['well'].coverage()).min()/10)
            for world in worlds.values():
                self.assertAlmostEqual(np.sum(world.coefficients**2), 5.)
                self.assertFalse(np.any(world.observed & world.reserved_unseen))
                np.testing.assert_array_equal(world.weights, worlds['well'].weights)
                np.testing.assert_array_equal(world.additive, worlds['well'].additive)

    def test_absent_pairs_and_paired_inputs(self):
        for seed in range(4000, 4004):
            base = MultiWorld(seed, 3)
            for condition in CONDITIONS:
                world = MultiWorld(seed, 3, condition)
                z = world.sample(8, 'test')[1]
                np.testing.assert_array_equal(z, base.sample(8, 'test')[1])
                for k in np.flatnonzero(~world.observed):
                    i, j = PAIRS[k]
                    a, b = np.eye(5)[i]*.01, np.eye(5)[j]*.01
                    difference = world.observe(z+a+b)-world.observe(z+a-b)-world.observe(z-a+b)+world.observe(z-a-b)
                    np.testing.assert_allclose(difference, 0, atol=2e-12)

    def test_population_bound_and_approximate_residual(self):
        world = MultiWorld(4000, 2)
        x, z = world.sample(1024, 'fit')
        state = fit_spectral(z, x, 2)
        for condition in ('well', 'approx_01', 'approx_03'):
            world = MultiWorld(4000, 2, condition)
            result = population_diagnostics(world, state)
            for k in np.flatnonzero(~world.observed):
                self.assertLessEqual(result['worst_target_risk'][k], result['bound'][k]+1e-8)
            self.assertEqual(result['misspecification_eta_squared'] == 0., condition == 'well')
        self.assertEqual(state['coefficients'].shape[-1], 2)


if __name__ == '__main__':
    unittest.main()
