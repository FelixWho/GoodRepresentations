import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import cramervonmises, norm
import torch

from figure6 import GaussianTest, METHODS, diagnostics, optimize, x_samples


class Figure6Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.randn(16, 2, dtype=torch.float64,
                             generator=torch.Generator().manual_seed(4))

    def test_cdf_statistics_against_integrals(self):
        for column in self.x.T:
            u = norm.cdf(np.sort(column.numpy()))
            bounds = np.r_[0, u, 1]
            cvm, ad = 0.0, 0.0
            for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
                cvm += quad(lambda t: (i / len(u) - t)**2, left, right)[0]
                ad += quad(lambda t: (i / len(u) - t)**2 / (t * (1 - t)),
                           left, right)[0]
            normalized_cvm = cvm - 1 / (12 * len(u)**2)
            expected = {"CramerVonMises": normalized_cvm,
                        "Watson": normalized_cvm - (u.mean() - 0.5)**2,
                        "AndersonDarling": len(u) * ad}
            for name, value in expected.items():
                self.assertAlmostEqual(GaussianTest(name, len(u))(column[:, None]).item(),
                                       value, places=9)
            self.assertAlmostEqual(len(u) * cvm,
                                   cramervonmises(column.numpy(), "norm").statistic)

    def test_epps_pulley_against_adaptive_quadrature(self):
        test = GaussianTest("EppsPulley", len(self.x)).to(self.x)
        for column, actual in zip(self.x.T, test(self.x)):
            x = column.numpy()
            def integrand(t):
                return abs(np.exp(1j * t * x).mean() - np.exp(-t*t/2))**2 * np.exp(-t*t/2)
            expected = len(x) * quad(integrand, -3, 3, epsabs=1e-12)[0]
            self.assertAlmostEqual(actual.item(), expected, delta=0.002)

    def test_all_gradients(self):
        x = self.x[:5].clone().requires_grad_()
        for name in METHODS:
            with self.subTest(name=name):
                self.assertTrue(torch.autograd.gradcheck(GaussianTest(name, len(x)).to(x), (x,)))

    def test_tail_gradients(self):
        x = torch.tensor([[-30.0], [-5.0], [4.0], [35.0]], requires_grad=True)
        for name in METHODS:
            score = GaussianTest(name, len(x)).to(x)(x).sum()
            gradient, = torch.autograd.grad(score, x)
            self.assertTrue(torch.isfinite(score))
            self.assertTrue(torch.isfinite(gradient).all())

    def test_x_has_gaussian_marginals_but_dependent_coordinates(self):
        x = x_samples(50000, 4, seed=0, shift=0).double()
        torch.testing.assert_close(x[:, 0].square(), x[:, 1].square())
        self.assertLess(x.mean(0).abs().max().item(), 0.02)
        self.assertLess((x.var(0) - 1).abs().max().item(), 0.02)
        self.assertLess((x[:, 0] * x[:, 1]).mean().abs().item(), 0.02)

    def test_optimization_changes_all_coordinates_and_reduces_plane_discrepancy(self):
        initial = x_samples(100, 4, seed=0)
        trained = optimize(initial, "EppsPulley", steps=500, slices=10, lr=0.01, seed=1)
        repeated = optimize(initial, "EppsPulley", steps=500, slices=10, lr=0.01, seed=1)
        torch.testing.assert_close(trained, repeated, rtol=0, atol=0)
        self.assertTrue(((trained - initial).square().sum(0) > 0).all())
        a = torch.eye(4)
        before, after = diagnostics(initial, a), diagnostics(trained, a)
        self.assertLess(after["plane_mmd2"], before["plane_mmd2"] / 4)
        self.assertLess(after["sliced_ep"], before["sliced_ep"])


if __name__ == "__main__":
    unittest.main()
