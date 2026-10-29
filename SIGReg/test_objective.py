"""Independent identities, quadrature checks, and estimator/gradient validation."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_jacobi
import torch

from objective import (EppsPulley, Model, beta_quadrature, certificate,
                       evaluate_matrix, optimize_two_variances, restricted_asymptotic)
from sigreg_full_matrix import empirical_sigreg, expected_ep, torch_quadrature


class ObjectiveTests(unittest.TestCase):
    def test_derivatives_and_bias(self):
        ep = EppsPulley(256)
        v = np.array([0.1, 0.7, 1.0, 2.0, 8.0])
        h = 1e-5
        np.testing.assert_allclose(ep(v, 1), (ep(v+h)-ep(v-h))/(2*h), rtol=2e-8)
        np.testing.assert_allclose(ep(v, 2), (ep(v+h, 1)-ep(v-h, 1))/(2*h), rtol=2e-8)
        self.assertGreater(ep(1, 1), 0)
        self.assertLess(ep(0.999), ep(1))

    def test_continuous_integral(self):
        ep = EppsPulley(32)
        for v in [0, 0.2, 1, 2, 10]:
            integral = 2*quad(lambda t: np.exp(-t*t/2) * (
                32*(np.exp(-v*t*t/2)-np.exp(-t*t/2))**2 + 1-np.exp(-v*t*t)),
                0, np.inf, epsabs=1e-10)[0]
            self.assertAlmostEqual(float(ep.continuous(v)), integral, places=10)

    def test_beta_rule_independently(self):
        for d, r in [(2, 1), (3, 1), (32, 8), (128, 64), (4096, 2048), (4096, 1024)]:
            p, w = beta_quadrature(d, r, 96)
            self.assertTrue(np.isfinite(w).all())
            alpha = r/d
            self.assertAlmostEqual(float(w @ p), alpha, places=13)
            self.assertAlmostEqual(float(w @ (p-alpha)**2),
                                   2*alpha*(1-alpha)/(d+2), places=13)
            if d < 1000:
                nodes, weights = roots_jacobi(96, (d-r)/2-1, r/2-1)
                np.testing.assert_allclose(p, (nodes+1)/2, atol=2e-15)
                np.testing.assert_allclose(w, weights/weights.sum(), atol=2e-13)

    def test_empirical_statistic_expectation(self):
        rng = np.random.default_rng(101)
        n, repetitions = 16, 12000
        ep = EppsPulley(n)
        quadrature = torch_quadrature(n, "cpu", torch.float64)
        for variance in [0, 0.2, 1, 2]:
            observations = []
            for _ in range(repetitions//200):
                samples = rng.normal(size=(200, n, 1))*np.sqrt(variance)
                phase = samples[..., 0, None]*ep.t
                error = (np.cos(phase).mean(axis=1)-ep.phi)**2 + np.sin(phase).mean(axis=1)**2
                observations.extend(n*(error @ ep.weights))
                # Treat repetitions as views: the function must average their statistics.
                measured = empirical_sigreg(torch.from_numpy(samples),
                                            torch.ones(1, 1, dtype=torch.float64), quadrature)
                self.assertAlmostEqual(float(measured), float(np.mean(n*(error @ ep.weights))), places=11)
            observations = np.array(observations)
            se = observations.std(ddof=1)/np.sqrt(repetitions)
            self.assertLessEqual(abs(observations.mean()-ep(variance)), 6*se+1e-11)

    def test_spherical_moments_and_sensitivity(self):
        # Exact circle integration at d=2 supplies a deterministic check of the lemma.
        theta = np.linspace(0, 2*np.pi, 16384, endpoint=False)
        a2 = np.stack((np.cos(theta)**2, np.sin(theta)**2), axis=1)
        self.assertAlmostEqual(float(np.mean((a2[:, 0]-a2[:, 1])**2)), 4/(2*4))
        ep = EppsPulley(32)
        h = 31*float(ep.weights @ ep.t**4)
        for s in [np.array([2., 0.]), np.array([10., 1.]), np.array([1., 1.])]:
            g = a2.T @ ep(a2 @ s, 1)/len(theta)
            self.assertLessEqual(g[0]-g[1], 2*h*(s[0]-s[1])/(2*4)+1e-10)
        # A rotated rank-one covariance has the same spherical variance.
        u = np.array([np.cos(.73), np.sin(.73)])
        a = np.column_stack((np.cos(theta), np.sin(theta)))
        variance = 2*(a @ u)**2
        self.assertAlmostEqual(float(np.mean((variance-1)**2)), 2/(2+2))

    def test_alignment_normalization(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=(2, 17, 6))
        self.assertAlmostEqual(float(((z-z.mean(axis=0))**2).mean()),
                               float(((z[0]-z[1])**2).mean()/4))

    def test_population_spectral_gradient_with_detached_directions(self):
        torch.manual_seed(41)
        quadrature = torch_quadrature(32, "cpu", torch.float64)
        for repeated in [False, True]:
            base = torch.eye(4, dtype=torch.float64) if repeated else torch.randn(4, 4, dtype=torch.float64)/2
            w = base.clone().requires_grad_()
            values, directions = torch.linalg.eigh(w @ w.T)
            exact = expected_ep(values.clamp_min(0), 32, quadrature).mean()
            grad_exact, = torch.autograd.grad(exact, w)
            detached = expected_ep((w.T @ directions.detach()).square().sum(0), 32, quadrature).mean()
            grad_detached, = torch.autograd.grad(detached, w)
            torch.testing.assert_close(grad_exact, grad_detached, atol=1e-11, rtol=1e-11)

    def test_isotropic_cross_evaluation_and_trace_bound(self):
        model = Model(d=8, r=3, n=16)
        w = np.sqrt(.7)*np.eye(8)
        result = evaluate_matrix(w, model, directions=1000)
        self.assertAlmostEqual(result["random_objective"], result["spectral_objective"])
        self.assertAlmostEqual(result["effective_rank"], 8)
        self.assertAlmostEqual(result["alignment"], .7*(3*.2+5*.4)/8)
        self.assertGreater(certificate(model)["K"], 0)

    def test_handoff_and_quadrature_convergence(self):
        model = Model()
        cert = certificate(model)
        self.assertAlmostEqual(cert["threshold"], 3191.40787395094, places=7)
        self.assertTrue(cert["collapse_certified"])
        self.assertTrue(cert["spectral_full_rank_certified"])
        for method in ["random", "spectral"]:
            coarse = optimize_two_variances(model, method, order=48)
            fine = optimize_two_variances(model, method, order=96)
            self.assertLess(abs(coarse["objective"]-fine["objective"]), 1e-10)
            self.assertLess(fine["kkt_residual"], 1e-6)
            if method == "random":
                self.assertLess(fine["s_bad"], 1e-9)
            else:
                self.assertGreater(fine["s_bad"], .8)

    def test_restricted_asymptotic_prediction(self):
        model = Model(d=32768, r=8192, n=4*32768)
        predicted = restricted_asymptotic(model)
        fitted = optimize_two_variances(model)
        self.assertLess(abs(fitted["s_bad"]-predicted["limiting_s_bad"]), .002)
        self.assertLess(abs(fitted["s_good"]-predicted["limiting_s_good"]), .002)

    def test_equal_correlation_control(self):
        model = Model(d=128, r=64, n=32, rho_good=.6, rho_bad=.6)
        cert = certificate(model)
        self.assertIsNone(cert["threshold"])
        self.assertFalse(cert["collapse_certified"])
        result = optimize_two_variances(model)
        self.assertAlmostEqual(result["s_good"], result["s_bad"], places=6)

    def test_rotated_observation_basis(self):
        rng = np.random.default_rng(72)
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        latent_w = rng.normal(size=(8, 8))/np.sqrt(8)
        physical_w = latent_w @ q.T
        views = rng.normal(size=(2, 13, 8))
        np.testing.assert_allclose((views @ q.T) @ physical_w.T, views @ latent_w.T, atol=3e-15)
        original = evaluate_matrix(latent_w, Model(d=8, r=4, n=32), directions=1024)
        rotated = evaluate_matrix(physical_w @ q, Model(d=8, r=4, n=32), directions=1024)
        for key in ["alignment", "variance_good", "variance_bad", "random_objective", "spectral_objective"]:
            self.assertAlmostEqual(original[key], rotated[key], places=12)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
