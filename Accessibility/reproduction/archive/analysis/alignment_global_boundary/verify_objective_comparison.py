"""Deterministic checks of exact-Gaussian encoder-flow objective comparisons.

The mathematical flow preserves standard Gaussian measure exactly.  RK4 and
Gauss-Hermite quadrature only approximate its numerical evaluation; this is not
a learned normalizing flow and not a neural-network training experiment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss


def quadrature(d: int, n: int):
    nodes, weights = hermgauss(n)
    nodes = nodes * np.sqrt(2)
    weights = weights / np.sqrt(np.pi)
    grid = np.meshgrid(*([nodes] * d), indexing="ij")
    wgrid = np.meshgrid(*([weights] * d), indexing="ij")
    return np.stack([x.ravel() for x in grid], axis=1), np.prod(
        np.stack(wgrid), axis=0
    ).ravel()


def velocity(z):
    return np.stack([-z[:, 0] * z[:, 1], z[:, 0] ** 2 - 1], axis=1)


def flow(z, time, max_step=0.001):
    z = z.copy()
    steps = max(1, int(np.ceil(abs(time) / max_step)))
    step = time / steps
    for _ in range(steps):
        k1 = velocity(z)
        k2 = velocity(z + step * k1 / 2)
        k3 = velocity(z + step * k2 / 2)
        k4 = velocity(z + step * k3)
        z += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return z


def objective_values(cross_cov):
    sign, logdet = np.linalg.slogdet(np.eye(2) - cross_cov.T @ cross_cov)
    if sign != 1:
        raise ValueError("Numerical cross covariance is infeasible.")
    return {
        "trace_score": float(np.trace(cross_cov)),
        "linear_predictor_score": float(np.sum(cross_cov**2)),
        "logdet_score_nats": float(-logdet / 2),
    }


def experiment(a, b, order, times):
    rho = np.array([a, b])
    base, weights = quadrature(4, order)
    x = base[:, :2]
    y = x * rho + base[:, 2:] * np.sqrt(1 - rho**2)
    # T_rho^2 = T_(rho^2). For an invertible encoder, trace against this
    # auxiliary Gaussian pair is exactly the unrestricted predictor score.
    y_squared_channel = x * rho**2 + base[:, 2:] * np.sqrt(1 - rho**4)
    u, uweights = quadrature(2, 36)
    basis2 = np.stack(
        [np.ones(len(u)), u[:, 0], u[:, 1],
         (u[:, 0]**2 - 1) / np.sqrt(2), u[:, 0] * u[:, 1],
         (u[:, 1]**2 - 1) / np.sqrt(2)], axis=1
    )
    base_scores = objective_values(np.diag(rho))
    base_scores["Bayes_predictor_score"] = float(np.sum(rho**2))
    coefficients = {
        "trace_score": a*b + 2*a*a - a - 2*b,
        "linear_predictor_score": 2*(3*a*a*b - a*a - 2*b*b),
        "logdet_score_nats": a*(a*b-a)/(1-a*a) + 2*b*(a*a-b)/(1-b*b),
        "Bayes_predictor_score": a*a*b*b + 2*a**4 - a*a - 2*b*b,
        "primitive_linear_risk": 3.0,
        "product_quadratic_risk": 8.0,
    }
    rows = []
    for time in times:
        fx, fy = flow(x, time), flow(y, time)
        cross_cov = fx.T @ (weights[:, None] * fy)
        scores = objective_values(cross_cov)
        f_squared_channel = flow(y_squared_channel, time)
        scores["Bayes_predictor_score"] = float(np.dot(
            weights, np.sum(fx * f_squared_channel, axis=1)))
        inverse = flow(u, -time)
        linear_coeff = u.T @ (uweights[:, None] * inverse)
        primitive_risk = np.dot(uweights, np.sum(inverse**2, axis=1)) - np.sum(linear_coeff**2)
        product = inverse[:, 0] * inverse[:, 1]
        coeff = basis2.T @ (uweights * product)
        product_risk = np.dot(uweights, product**2) - coeff @ coeff
        gain = scores["trace_score"] - base_scores["trace_score"]
        rows.append({
            "time": time,
            "cross_covariance": cross_cov.tolist(),
            "scores": scores,
            "score_changes_over_time_squared": {
                key: (scores[key] - value) / time**2
                for key, value in base_scores.items()
            },
            "primitive_linear_risk": float(primitive_risk),
            "product_quadratic_risk": float(product_risk),
            "risk_changes_over_time_squared": {
                "primitive_linear_risk": float(primitive_risk / time**2),
                "product_quadratic_risk": float(product_risk / time**2),
            },
            "joint_nonGaussianity_KL_via_invariance_nats": float(
                base_scores["logdet_score_nats"] - scores["logdet_score_nats"]
            ),
            "primitive_risk_lower_bound_from_trace_gain": (
                float(gain / (a*a-b)) if a*a > b and gain > 0 else None
            ),
            "Gaussian_moment_quadrature_error": {
                "mean_norm": float(np.linalg.norm(uweights @ inverse)),
                "covariance_frobenius": float(np.linalg.norm(
                    inverse.T @ (uweights[:, None] * inverse) - np.eye(2))),
                "fourth_moment_max": float(np.max(np.abs(uweights @ (inverse**4) - 3))),
            },
        })
    return {
        "correlations": [a, b],
        "quadrature_order_per_axis": order,
        "base_scores": base_scores,
        "analytic_time_squared_coefficients": coefficients,
        "rows": rows,
    }


def main():
    report = {
        "note": "Analytic Gaussian-preserving construction; numerical evaluation only.",
        "experiments": [
            experiment(0.9, 0.1, 20, [0.01, 0.025, 0.05, 0.1]),
            experiment(0.99, 0.7, 20, [0.01, 0.05]),
        ],
        "linear_predictor_higher_order_direction": {
            "a": 0.93, "b": 0.47, "m": 3,
            "coefficient_divided_by_2_m_factorial": (
                5 * 0.93**4 * 0.47 - 0.93**2 - 4 * 0.47**2
            ),
            "m1_best_possible_coefficient_divided_by_2": (
                9 * 0.93**4 / 8 - 0.93**2
            ),
            "note": "Positive m3 curvature but no positive m1 curvature at a=.93.",
        },
    }
    target = Path(__file__).with_name("objective_comparison_results.json")
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
