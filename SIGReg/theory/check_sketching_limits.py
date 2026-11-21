"""Numerical cross-checks for SKETCHING_LIMITS.tex; not a substitute for proofs."""

import json
import math
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objective import EppsPulley, beta_quadrature


def D(d, j=4):
    return math.prod(d + 2 * i for i in range(j))


def x_scores(d, rho, n=1000, order=96, angles=256):
    """Integrate the spherical marginal exactly reduced to Beta x circle."""
    ep = EppsPulley(n)
    s, weights = beta_quadrature(d, 2, order)
    theta = np.arange(angles) * (2 * np.pi / angles)
    h = s[:, None] * np.sin(2 * theta)[None, :] / 2
    z = rho * h[..., None] * ep.t**2
    delta = ep.phi * (2 * np.sinh(z / 2)**2)
    pop = float(weights @ ((delta**2 @ ep.weights).mean(axis=1)))
    cross = float(weights @ ((2 * ep.phi * delta @ ep.weights).mean(axis=1)))
    l4 = float(ep.weights @ (ep.t**4 * ep.phi**2))
    l8 = float(ep.weights @ (ep.t**8 * ep.phi**2))
    u8 = float(ep.weights @ (ep.t**8 * ep.phi**2
                            * np.cosh(rho * ep.t**2 / 2)**2))
    lower = 9 * rho**4 * l8 / (4 * D(d))
    upper = 9 * rho**4 * u8 / (4 * D(d))
    gap = (n - 1) * pop - cross
    gap_upper = (n - 1) * upper - rho**2 * l4 / D(d, 2)
    threshold = 1 + 4 * l4 * (d + 4) * (d + 6) / (9 * rho**2 * u8)
    np.testing.assert_allclose(weights @ (h**2).mean(axis=1),
                               1 / D(d, 2), rtol=1e-10)
    np.testing.assert_allclose(weights @ (h**4).mean(axis=1),
                               9 / D(d), rtol=1e-10)
    assert lower <= pop <= upper
    assert gap <= gap_upper
    if n < threshold:
        assert gap < 0
    return dict(d=d, rho=rho, n=n, population_loss=pop,
                scaled_loss=d**4 * pop, lower=lower, upper=upper,
                expected_batch_gap=gap, gap_upper=gap_upper,
                sufficient_n_threshold=threshold)


def product_bounds(d=1024):
    sigma, r = 0.25, 15 / 16

    def moment(p):
        return sum(math.comb(p, j) * r**((p - j) / 2) * sigma**j
                   * math.prod(range(1, j, 2)) for j in range(0, p + 1, 2))

    m4, m8 = moment(4), moment(8)
    np.testing.assert_allclose(m4, 3 - 2 * r**2)
    w2 = (np.sqrt(2 - 2 * np.sqrt(2 / np.pi))
          - np.sqrt(2 - 2 * np.sqrt(r)))**2
    tv = 1 - (m8 - m4**2 + 96) / (d * r**4)
    assert w2 > 0.147 and tv > 0.87

    # Check the product-CF telescoping bound on actual unit directions.
    rng = np.random.default_rng(7)
    a = rng.normal(size=(256, d))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    ep = EppsPulley(1000)
    for t, q in zip(ep.t[1:], ep.phi[1:]):
        cf = np.prod(np.cos(np.sqrt(r) * t * a), axis=1) * np.exp(-sigma**2 * t*t / 2)
        bound = r**2 * t**4 * (a**4).sum(axis=1) / 6
        assert np.all(abs(cf - q) <= bound + 1e-14)
    return dict(d=d, marginal_fourth_moment=m4, marginal_eighth_moment=m8,
                normalized_W2_squared_lower=w2, TV_lower=tv)


def shift_scores(d=1024, n=1000, rho=1.0, order=96, angles=256):
    """Exact population integrals for adding/removing the known shift (1,1)."""
    ep = EppsPulley(n)
    s, weights = beta_quadrature(d, 2, order)
    theta = np.arange(angles) * 2 * np.pi / angles
    h = s[:, None] * np.cos(theta) * np.sin(theta)
    v = np.sqrt(s[:, None]) * (np.cos(theta) + np.sin(theta))
    p = ep.phi * np.cosh(rho * h[..., None] * ep.t**2)
    phase = v[..., None] * ep.t
    shift = float(weights @ (
        (4 * p * ep.phi * np.sin(phase / 2)**2 @ ep.weights).mean(axis=1)))
    centered = x_scores(d, rho, n, order, angles)
    baseline = float(ep.weights @ (1 - ep.phi**2))
    ex = baseline + centered["expected_batch_gap"]
    direct = float(weights @ (
        ((n * abs(p * np.exp(1j * phase) - ep.phi)**2 + 1 - p**2)
         @ ep.weights).mean(axis=1)))
    np.testing.assert_allclose(direct, ex + n * shift, rtol=1e-12)
    r0 = centered["population_loss"]
    return dict(d=d, n=n, rho=rho, population_shift_cost=shift,
                centered_R=r0, shifted_R=r0 + shift,
                population_ratio=(r0 + shift) / r0,
                centered_expected=ex, shifted_expected=direct,
                gaussian_expected=baseline,
                expected_reduction_percent=100 * n * shift / direct)


def compression_checks():
    """Cross-check determinant chi-square against independent Gaussian integration."""
    rho = 0.5
    nodes, weights = hermgauss(64)
    x = np.stack(np.meshgrid(nodes * np.sqrt(2), nodes * np.sqrt(2)), axis=-1)
    integration_weights = np.outer(weights, weights) / np.pi
    rows = []
    for eigenvalues in (np.array([0.8, -0.4]), np.array([0.2, -0.1]),
                        np.array([0.6, 0.0])):
        likelihood = np.zeros(x.shape[:2])
        for sign in (-1, 1):
            variances = 1 + sign * rho * eigenvalues
            likelihood += np.exp(((1 - 1 / variances) * x**2).sum(axis=-1) / 2
                                 - np.log(variances).sum() / 2) / 2
        integrated = float(((likelihood - 1)**2 * integration_weights).sum())
        z = rho**2 * eigenvalues**2
        exact = float((np.expm1(-np.log1p(-z).sum() / 2)
                       + np.expm1(-np.log1p(z).sum() / 2)) / 2)
        upper = 3 * rho**4 * (eigenvalues @ eigenvalues)**2 / (8 * (1 - rho**2)**3)
        np.testing.assert_allclose(integrated, exact, rtol=1e-10)
        assert exact <= upper
        rows.append(dict(eigenvalues=eigenvalues.tolist(), chi2=exact,
                         integrated_chi2=integrated, upper=upper))
    return dict(chi2_checks=rows, necessary_n_at_d1024_rho_half={
        str(k): D(1024) / (4 * D(k)) for k in (1, 10, 128)})


if __name__ == "__main__":
    rows = []
    for d in (32, 128, 512, 1024):
        for rho in (0.5, 0.9, 1.0):
            row = x_scores(d, rho)
            fine = x_scores(d, rho, order=160, angles=512)
            for key in ("population_loss", "expected_batch_gap"):
                np.testing.assert_allclose(row[key], fine[key], rtol=1e-9)
            rows.append(row)
    result = dict(description="Numerical checks of analytic bounds, not proofs.",
                  product=product_bounds(), x_family=rows,
                  compression=compression_checks())
    shifted = []
    for d, n, rho in ((128, 100, 1.0), (512, 1000, 1.0), (1024, 100, 1.0),
                      (1024, 1000, 1.0), (1024, 1000, 0.9)):
        row = shift_scores(d, n, rho)
        fine = shift_scores(d, n, rho, order=160, angles=512)
        for key in ("population_shift_cost", "centered_R", "shifted_expected"):
            np.testing.assert_allclose(row[key], fine[key], rtol=1e-9)
        shifted.append(row)
    result["translation_control"] = shifted
    output = Path(__file__).with_name("sketching_limits_checks.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(product=result["product"], x_at_d1024=rows[-3:],
                          translation_control=shifted,
                          compression=result["compression"]), indent=2))
