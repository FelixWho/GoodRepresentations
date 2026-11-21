"""Reproducible numerical checks of the ideal precision-sampler ODE.

These checks are not a formal proof, a discrete-training convergence result,
or a finite-particle experiment. Matrix errors are Frobenius norms, spectrum
floors are covariance eigenvalues (squared representation units), and the
Lyapunov values are dimensionless for the normalized ODE.

Run from the repository root:
  .venv/bin/python SIGReg/theory/check_precision_sampler.py
"""

from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.integrate import solve_ivp


def phi(x):
    """Nonnegative x - 1 - log(x), evaluated accurately near one."""
    x = np.asarray(x)
    return x - 1 - np.log1p(x - 1)


def scalar_lyapunov(s, q, a, kappa):
    if np.any(np.asarray(s) <= 0) or np.any(np.asarray(q) < 0):
        raise ValueError("The scalar Lyapunov function needs s > 0 and q >= 0.")
    return phi(a * np.asarray(s)) + (np.asarray(q) - a) ** 2 / kappa


def matrix_lyapunov(w, q, a):
    """Evaluate F+H from positive eigenvalues, independently of its derivative."""
    sigma = w @ w.T
    ea, ua = np.linalg.eigh(a)
    ahalf = (ua * np.sqrt(ea)) @ ua.T
    es, us = np.linalg.eigh(sigma)
    shalf = (us * np.sqrt(es)) @ us.T
    f_eigenvalues = np.linalg.eigvalsh(ahalf @ w.T @ w @ ahalf)
    h_eigenvalues = np.linalg.eigvalsh(shalf @ q @ shalf)
    if min(f_eigenvalues.min(), h_eigenvalues.min()) <= 0:
        raise ValueError("Lyapunov arguments must be positive definite.")
    return float(phi(f_eigenvalues).sum() + phi(h_eigenvalues).sum())


def matrix_flow(w, q, a, kappa):
    sigma = w @ w.T
    return q @ w - w @ a, kappa * (np.eye(len(w)) - (sigma @ q + q @ sigma) / 2)


def matrix_derivative(w, q, a, kappa):
    sigma = w @ w.T
    eye = np.eye(len(w))
    error = q - np.linalg.solve(sigma, eye)
    gradient = w @ a - np.linalg.solve(w.T, eye)
    # ||Sigma E Q^{-1/2}||_F^2, using a Cholesky factor without commuting matrices.
    factor = np.linalg.cholesky(q)
    weighted = np.linalg.solve(factor, (sigma @ error).T).T
    positive_term = float(np.trace(sigma @ error @ error))
    dissipation = float(np.sum(weighted ** 2))
    exact = -2 * float(np.sum(gradient ** 2)) + 2 * positive_term - kappa * dissipation
    return exact, gradient, error, positive_term, dissipation


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])


def spd(rng, dimension, low, high):
    orthogonal, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    return (orthogonal * rng.uniform(low, high, dimension)) @ orthogonal.T


def derivative_checks():
    records = []
    for seed in range(20):
        rng = np.random.default_rng(2026110200 + seed)
        dimension = 2 + seed % 4
        a = spd(rng, dimension, .6, 1.7)
        q = spd(rng, dimension, .5, 1.7)
        u, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
        v, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
        w = (u * rng.uniform(.6, 1.5, dimension)) @ v.T
        kappa = float(rng.uniform(3, 40))
        dw, dq = matrix_flow(w, q, a, kappa)
        speed = max(1., np.linalg.norm(dw) / np.linalg.norm(w),
                    np.linalg.norm(dq) / np.linalg.norm(q))
        step = 2e-5 / speed
        analytic, _, _, _, _ = matrix_derivative(w, q, a, kappa)
        numerical = (matrix_lyapunov(w + step * dw, q + step * dq, a)
                     - matrix_lyapunov(w - step * dw, q - step * dq, a)) / (2 * step)
        absolute_error = abs(analytic - numerical)
        scaled_error = absolute_error / max(1., abs(analytic), abs(numerical))
        commutator = np.linalg.norm((w @ w.T) @ q - q @ (w @ w.T))
        assert commutator > 1e-5, "A commuting test would miss matrix-order errors."
        assert scaled_error < 2e-7, (seed, analytic, numerical, scaled_error)
        records.append(dict(seed=2026110200 + seed, dimension=dimension, kappa=kappa,
                            finite_difference_step=step, analytic_derivative=analytic,
                            central_difference_derivative=numerical,
                            absolute_error=absolute_error, scaled_error=scaled_error,
                            covariance_precision_commutator_frobenius=float(commutator)))
    return records


def scalar_checks():
    cases = [
        dict(name="small_variance", a=1.4, kappa=3., s0=.08, q0=1.),
        dict(name="large_variance", a=2.3, kappa=12., s0=3., q0=.1),
        dict(name="zero_initial_sampler_variance", a=1.7, kappa=4., s0=.05, q0=0.),
    ]
    records = []
    for config in cases:
        a, kappa = config["a"], config["kappa"]
        times = np.r_[0., np.linspace(.01, 100., 1201)]
        def rhs(_time, state):
            s, q = state
            return [2 * s * (q - a), kappa * (1 - s * q)]
        result = solve_ivp(rhs, (0., 100.), [config["s0"], config["q0"]],
                           method="Radau", t_eval=times, rtol=1e-10, atol=1e-12)
        assert result.success, result.message
        s, q = result.y
        assert np.all(s > 0) and np.all(q[times > 0] > 0)
        lyapunov = scalar_lyapunov(s, q, a, kappa)
        initial_lyapunov = float(lyapunov[0])
        floor = float(np.exp(-1 - initial_lyapunov) / a)
        largest_increase = float(np.max(np.diff(lyapunov)))
        assert largest_increase < 2e-9
        assert s.min() >= floor - 1e-10
        convergence_error = float(max(abs(a * s[-1] - 1), abs(q[-1] / a - 1)))
        assert convergence_error < 1e-8
        record = dict(**config, horizon=100., solver="Radau", rtol=1e-10, atol=1e-12,
                      lyapunov_definition="phi(a*s) + (q-a)^2/kappa; phi(x)=x-1-log(x)",
                      analytic_lyapunov_derivative="-2*s*(q-a)^2",
                      initial_lyapunov=initial_lyapunov,
                      certified_variance_floor=floor,
                      observed_minimum_variance=float(s.min()),
                      maximum_sampled_lyapunov_increase=largest_increase,
                      final_s=float(s[-1]), final_q=float(q[-1]),
                      final_normalized_equilibrium_error=convergence_error,
                      evaluations=int(result.nfev))
        records.append(record)
    return records


def matrix_ode_check():
    a = rotation(.37) @ np.diag([1.1, 1.3]) @ rotation(.37).T
    eigenvalues, vectors = np.linalg.eigh(a)
    inverse_half = (vectors * eigenvalues ** -.5) @ vectors.T
    w0 = rotation(.3) @ np.diag([1.05, .97]) @ inverse_half
    q0 = rotation(-.5) @ np.diag([.95, 1.06]) @ rotation(-.5).T
    initial_commutator = float(np.linalg.norm(a @ (w0.T @ w0) - (w0.T @ w0) @ a))
    assert initial_commutator > 1e-5
    l0 = matrix_lyapunov(w0, q0, a)
    lower, upper = np.exp(-1 - l0), 2 * (1 + l0)
    floor = lower / np.linalg.eigvalsh(a).max()
    ceiling = upper / np.linalg.eigvalsh(a).min()
    sufficient_kappa = 2 * upper / floor ** 2
    kappa = 1.25 * sufficient_kappa
    times = np.linspace(0., 40., 1201)
    def rhs(_time, state):
        w = state[:4].reshape(2, 2)
        q = state[4:].reshape(2, 2)
        dw, dq = matrix_flow(w, q, a, kappa)
        return np.r_[dw.ravel(), dq.ravel()]
    result = solve_ivp(rhs, (0., 40.), np.r_[w0.ravel(), q0.ravel()],
                       method="Radau", t_eval=times, rtol=1e-10, atol=1e-12)
    assert result.success, result.message
    target = np.linalg.inv(a)
    records = []
    coefficient = kappa * floor ** 2 / upper - 2
    assert coefficient > 0
    for time, state in zip(times, result.y.T):
        w = state[:4].reshape(2, 2)
        q = state[4:].reshape(2, 2)
        sigma = w @ w.T
        assert np.linalg.norm(q - q.T) < 1e-10
        minimum_covariance = float(np.linalg.eigvalsh(sigma).min())
        minimum_precision = float(np.linalg.eigvalsh(q).min())
        value = matrix_lyapunov(w, q, a)
        derivative, gradient, _, term, dissipation = matrix_derivative(w, q, a, kappa)
        theorem_upper = -2 * float(np.sum(gradient ** 2)) - coefficient * term
        assert derivative <= theorem_upper + 2e-9
        assert dissipation >= floor ** 2 / upper * term - 2e-10
        assert minimum_covariance >= floor - 1e-9
        assert minimum_precision >= lower / ceiling - 1e-9
        records.append(dict(time=float(time), lyapunov=value,
                            minimum_covariance_eigenvalue=minimum_covariance,
                            minimum_precision_eigenvalue=minimum_precision,
                            gram_error_frobenius=float(np.linalg.norm(w.T @ w - target))))
    values = np.array([row["lyapunov"] for row in records])
    maximum_increase = float(np.max(np.diff(values)))
    assert values.max() <= l0 + 2e-9 and maximum_increase < 2e-9
    assert records[-1]["gram_error_frobenius"] < 1e-8
    return dict(A=a.tolist(), W0=w0.tolist(), Q0=q0.tolist(), initial_lyapunov=l0,
                lower_auxiliary_spectral_bound=float(lower),
                upper_auxiliary_spectral_bound=float(upper),
                covariance_floor=float(floor), covariance_ceiling=float(ceiling),
                sufficient_kappa_strict_threshold=float(sufficient_kappa),
                chosen_kappa=float(kappa), horizon=40., solver="Radau",
                rtol=1e-10, atol=1e-12, evaluations=int(result.nfev),
                initial_A_gram_commutator_frobenius=initial_commutator,
                maximum_sampled_lyapunov_increase=maximum_increase,
                observed_minimum_covariance_eigenvalue=min(
                    row["minimum_covariance_eigenvalue"] for row in records),
                final_gram_error_frobenius=records[-1]["gram_error_frobenius"],
                sampled_trajectory=records[::40])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("precision_sampler_checks.json"))
    args = parser.parse_args()
    derivative = derivative_checks()
    scalar = scalar_checks()
    matrix = matrix_ode_check()
    report = dict(
        status="all numerical checks passed",
        warning="Numerical checks support the algebra; they are not a proof or a finite-particle/discrete-training guarantee.",
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                      scipy=scipy.__version__, platform=platform.platform()),
        threads=1,
        metric_definitions=dict(
            variance_floor="Minimum eigenvalue of encoder covariance; squared representation units.",
            gram_error_frobenius="Frobenius norm of W^T W - A^{-1}; not a prediction MSE.",
            lyapunov="Dimensionless F+H for the normalized matrix ODE, or the stated scalar Lyapunov.",
            derivative_scaled_error="Absolute central-difference discrepancy divided by max(1, absolute derivative values).",
            equilibrium_error="Maximum of |a*s-1| and |q/a-1|; dimensionless."),
        matrix_derivative_checks=derivative,
        scalar_ode_checks=scalar,
        unrestricted_matrix_ode_check=matrix)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(
        status=report["status"], output=str(args.output),
        matrix_derivative_states=len(derivative),
        maximum_derivative_scaled_error=max(row["scaled_error"] for row in derivative),
        scalar_cases=len(scalar),
        matrix_gram_error_frobenius=matrix["final_gram_error_frobenius"],
        matrix_covariance_floor=matrix["covariance_floor"],
        matrix_observed_minimum_covariance_eigenvalue=matrix[
            "observed_minimum_covariance_eigenvalue"]), indent=2))


if __name__ == "__main__":
    main()
