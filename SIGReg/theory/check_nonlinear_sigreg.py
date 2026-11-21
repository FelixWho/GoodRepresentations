"""Interval checks for the nonlinear SIGReg collapse theorem.

This certifies a global curvature bound for the specified finite quadrature
and checks the theorem's numerical examples. It does not train an encoder.
Run: .venv/bin/python SIGReg/theory/check_nonlinear_sigreg.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from mpmath import iv


def enclosure(x):
    return dict(lower=str(x.a), upper=str(x.b))


def nonlinear_comparison():
    """Independent sampled finite-batch check with a bounded nonlinear encoder."""
    seed, count, n, dimension, directions = 2026110207, 8192, 32, 2, 16
    rng = np.random.default_rng(seed)
    rho_g, rho_b, lam = .6, .2, .0044
    beta = lam / (1 - lam)
    knots = np.arange(17) * 3 / 16
    target = np.exp(-knots ** 2 / 2)
    weights = np.full(17, 2 * 3 / 16) * target
    weights[[0, -1]] /= 2
    mean_cos = np.exp(-.5)

    def score(features, axes):
        projections = np.einsum('bnd,bkd->bnk', features, axes)
        phase = projections[..., None] * knots
        real = np.cos(phase).mean(axis=1)
        imag = np.sin(phase).mean(axis=1)
        return n * (((real - target) ** 2 + imag ** 2) @ weights).mean(axis=1)

    differences = []
    for _ in range(count // 64):
        x = rng.normal(size=(64, n, dimension))
        sg, sb = np.sin(x[..., 0]), np.sin(x[..., 1])
        cg, cb = np.cos(x[..., 0]) - mean_cos, np.cos(x[..., 1]) - mean_cos
        averaged = np.stack([sg, cg], axis=-1)
        encoder = np.stack([sg + .3 * sb + .2 * sg * sb, cg + .6 * cb], axis=-1)
        axes = rng.normal(size=(64, directions, dimension))
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        differences.extend(score(encoder, axes) - score(averaged, axes))
    differences = np.asarray(differences)
    var_sin = (1 - np.exp(-2)) / 2
    var_cos = (1 + np.exp(-2)) / 2 - np.exp(-1)
    cross_sin = lambda rho: np.exp(-1) * np.sinh(rho)
    cross_cos = lambda rho: np.exp(-1) * (np.cosh(rho) - 1)
    residual_energy = .3 ** 2 * var_sin + .2 ** 2 * var_sin ** 2 + .6 ** 2 * var_cos
    residual_cross = (.3 ** 2 * cross_sin(rho_b)
                      + .2 ** 2 * cross_sin(rho_g) * cross_sin(rho_b)
                      + .6 ** 2 * cross_cos(rho_b))
    exact_alignment_change = (residual_energy - residual_cross) / (2 * dimension)
    q2 = weights @ knots ** 2
    constant = (n - 1) * q2 + n * .41
    delta = (1 - rho_b) / 2 - beta * constant
    lower_bound = delta * residual_energy / dimension
    measured_change = exact_alignment_change + beta * differences.mean()
    standard_error = beta * differences.std(ddof=1) / np.sqrt(count)
    assert measured_change - 5 * standard_error > lower_bound
    return dict(
        seed=seed, independent_batches=count, batch_size=n, directions_per_batch=directions,
        encoder='(sin(g)+.3*sin(b)+.2*sin(g)*sin(b), cos(g)-exp(-.5)+.6*(cos(b)-exp(-.5)))',
        conditional_average='(sin(g), cos(g)-exp(-.5))',
        residual_mean_squared_norm=float(residual_energy),
        exact_alignment_objective_change=float(exact_alignment_change),
        monte_carlo_total_objective_change=float(measured_change),
        monte_carlo_standard_error=float(standard_error),
        theorem_lower_bound_on_objective_change=float(lower_bound),
        note='Positive change means deleting weak dependence improves the composite objective; these changes are not prediction MSE. This sampled check is not the proof.')


def main():
    iv.dps = 40
    h = iv.mpf(3) / 16
    q2 = iv.mpf(0)
    target_q2 = iv.mpf(0)
    coefficients = []
    for index in range(17):
        t = h * index
        target = iv.exp(-t * t / 2)
        weight = h * target * (1 if index in (0, 16) else 2)
        q2 += weight * t * t
        coefficient = weight * target * t * t
        target_q2 += coefficient
        coefficients.append(coefficient)

    # In theta = h*y coordinates, k_target''(y) = -sum c_l cos(l*theta).
    # Its theta derivative is bounded by sum l*c_l. Every point on the
    # periodic domain lies within pi/grid_size of a checked grid point.
    grid_size = 2048
    derivative_bound = sum(index * c for index, c in enumerate(coefficients))
    largest_upper = iv.mpf('-inf')
    for j in range(grid_size):
        theta = 2 * iv.pi * j / grid_size
        value = -sum(c * iv.cos(index * theta)
                     for index, c in enumerate(coefficients))
        if value.b > largest_upper:
            largest_upper = value.b
    curvature_upper = largest_upper + derivative_bound * iv.pi / grid_size
    certified_bound = iv.mpf('0.41')
    assert curvature_upper.b < certified_bound.a

    cases = []
    for n, lam_text in [(32, '0.0044'), (256, '0.00053')]:
        lam = iv.mpf(lam_text)
        beta = lam / (1 - lam)
        cg, cb = iv.mpf('0.2'), iv.mpf('0.4')
        constant = (n - 1) * q2 + n * certified_bound
        negative_zero_slope = (n - 1) * q2 - n * target_q2
        weak_margin = cb - beta * constant
        strong_slope = cg - beta * negative_zero_slope
        assert weak_margin.a > 0
        assert strong_slope.b < 0
        cases.append(dict(batch_size=n, lambda_decimal=lam_text,
                          rho_strong='0.6', rho_weak='0.2',
                          nonlinear_collapse_constant=enclosure(constant),
                          weak_removal_margin=enclosure(weak_margin),
                          strong_variance_slope_at_zero=enclosure(strong_slope)))

    result = dict(
        purpose='Interval checks of the nonlinear collapse theorem constants; no training',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interval_decimal_precision=iv.dps,
        Q2=enclosure(q2), target_Q2=enclosure(target_q2),
        curvature_grid_size=grid_size,
        curvature_grid_maximum_upper=enclosure(largest_upper),
        curvature_theta_derivative_bound=enclosure(derivative_bound),
        certified_global_curvature_upper=enclosure(curvature_upper),
        bound_used='0.41', examples=cases,
        nonlinear_encoder_comparison=nonlinear_comparison(),
        note='The derivative bound covers points between grid nodes; the check is not just a sampled maximum.')
    destination = Path(__file__).with_name('nonlinear_sigreg_checks.json')
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
