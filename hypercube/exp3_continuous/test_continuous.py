import unittest
from itertools import product

import torch
from torch import nn

from hypercube.exp3_continuous.data import sample_views, terms
from hypercube.exp3_continuous.evaluation import probe_scores, response_curves


class ContinuousTests(unittest.TestCase):
    def test_generator_and_independent_views(self):
        s = torch.tensor(list(product((-1., 1.), repeat=4)))
        torch.testing.assert_close(terms(s).T @ terms(s), 16 * torch.eye(10))
        mixing = torch.eye(10, 32)
        rng = torch.Generator().manual_seed(42)
        factors, views = sample_views(mixing, 4096, rng)
        repeated, repeated_views = sample_views(mixing, 4096, rng.manual_seed(42))
        torch.testing.assert_close(factors, repeated)
        torch.testing.assert_close(views, repeated_views)
        self.assertTrue((factors.abs() <= 1).all())
        torch.testing.assert_close(factors.var(0), torch.full((4,), 1/3), atol=0.02, rtol=0)
        noise = views - terms(factors) @ mixing
        self.assertAlmostEqual(noise.std().item(), 0.1, places=2)
        self.assertLess((noise[0] * noise[1]).mean().abs().item(), 0.0002)

    def test_probes_hold_assignment_fixed_on_test(self):
        rng = torch.Generator().manual_seed(13)
        fit, test = [torch.rand(n, 4, generator=rng) for n in (128, 96)]
        def represent(s):
            return 2 - 3 * s[:, [2, 0, 3, 1]]
        scores = probe_scores(represent(fit), fit, represent(test), test)
        self.assertEqual(scores["coordinates_for_ABCD"], [2, 4, 1, 3])
        self.assertAlmostEqual(scores["mean_coordinate_r2"], 1)
        self.assertAlmostEqual(scores["mean_linear_r2"], 1)
        changed = probe_scores(represent(fit), fit, represent(test).roll(1, 1), test)
        self.assertEqual(scores["coordinates_for_ABCD"], changed["coordinates_for_ABCD"])
        self.assertLess(changed["mean_coordinate_r2"], 0)

    def test_rotated_code_and_collapsed_coordinates(self):
        s = torch.tensor(list(product((-1., 1.), repeat=4)))
        rotation = torch.tensor([[1., 1., 1., 1.], [1., -1., 1., -1.],
                                 [1., 1., -1., -1.], [1., -1., -1., 1.]]) / 2
        z = s @ rotation
        scores = probe_scores(z, s, z, s)
        self.assertAlmostEqual(scores["mean_coordinate_r2"], 0.25)
        self.assertAlmostEqual(scores["mean_linear_r2"], 1)
        scores = probe_scores(z * 0, s, z * 0, s)
        self.assertEqual(scores["mean_coordinate_r2"], 0)
        self.assertEqual(scores["mean_linear_r2"], 0)

    def test_sweep_holds_other_factors_fixed(self):
        mixing = torch.eye(10, 32)
        model = nn.Linear(32, 4, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(4, 32))
        grid = torch.linspace(-1, 1, 7)
        anchors = torch.rand(16, 4)
        curves = response_curves(model, mixing, anchors, grid)
        torch.testing.assert_close(curves, torch.eye(4)[:, None, :] * grid.abs()[None, :, None])


if __name__ == "__main__":
    unittest.main()
