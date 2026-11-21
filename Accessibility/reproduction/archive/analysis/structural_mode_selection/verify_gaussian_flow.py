"""Deterministic quadrature checks for a Gaussian-preserving encoder flow.

This is numerical verification of an analytic construction, not neural training.
The exact construction has vector field v(x,y)=(-xy,x*x-1).
"""
import json
import numpy as np
from numpy.polynomial.hermite import hermgauss


def quadrature(d, n):
    q, w = hermgauss(n)
    q = q * np.sqrt(2)
    w = w / np.sqrt(np.pi)
    grids = np.meshgrid(*([q] * d), indexing="ij")
    weights = np.meshgrid(*([w] * d), indexing="ij")
    return np.stack([a.ravel() for a in grids], axis=1), np.prod(np.stack(weights), axis=0).ravel()


def velocity(z):
    return np.stack([-z[:, 0] * z[:, 1], z[:, 0] ** 2 - 1], axis=1)


def flow(z, t):
    z = z.copy()
    steps = max(1, int(np.ceil(abs(t) / 0.001)))
    h = t / steps
    for _ in range(steps):
        a = velocity(z)
        b = velocity(z + h * a / 2)
        c = velocity(z + h * b / 2)
        d = velocity(z + h * c)
        z += h * (a + 2 * b + 2 * c + d) / 6
    return z


a, b = 0.9, 0.1
pair_base, wp = quadrature(4, 12)
x = pair_base[:, :2]
y = x * np.array([a, b]) + pair_base[:, 2:] * np.sqrt(1 - np.array([a, b]) ** 2)
u, wu = quadrature(2, 32)
phi = np.stack([np.ones(len(u)), u[:, 0], u[:, 1], (u[:, 0] ** 2 - 1) / np.sqrt(2), u[:, 0] * u[:, 1], (u[:, 1] ** 2 - 1) / np.sqrt(2)], axis=1)
base_loss = np.dot(wp, np.sum((x - y) ** 2, axis=1))
rows = []
for t in [0.01, 0.025, 0.05, 0.1]:
    fx, fy = flow(x, t), flow(y, t)
    loss = np.dot(wp, np.sum((fx - fy) ** 2, axis=1))
    z = flow(u, -t)
    linear = u.T @ (wu[:, None] * z)
    primitive_risk = np.dot(wu, np.sum(z * z, axis=1)) - np.sum(linear * linear)
    product = z[:, 0] * z[:, 1]
    coeffs = phi.T @ (wu * product)
    interaction_risk = np.dot(wu, product * product) - np.dot(coeffs, coeffs)
    moments = {
        "mean_norm": float(np.linalg.norm(wu @ z)),
        "covariance_error": float(np.linalg.norm(z.T @ (wu[:, None] * z) - np.eye(2))),
        "fourth_moment_error": float(np.max(np.abs(wu @ (z ** 4) - 3))),
    }
    rows.append({
        "t": t,
        "alignment_loss": float(loss),
        "alignment_change_over_t2": float((loss - base_loss) / t**2),
        "primitive_linear_risk_over_t2": float(primitive_risk / t**2),
        "interaction_quadratic_risk_over_t2": float(interaction_risk / t**2),
        "Gaussian_moment_quadrature_check": moments,
    })

report = {
    "view_correlations": [a, b],
    "analytic_t0_limits": {
        "alignment_change_over_t2": -2 * (a * b + 2 * a * a - a - 2 * b),
        "primitive_linear_risk_over_t2": 3,
        "interaction_quadratic_risk_over_t2": 8,
    },
    "rows": rows,
}
print(json.dumps(report, indent=2))
