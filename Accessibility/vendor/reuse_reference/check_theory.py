"""Exact finite-grid checks, not a trained-encoder or finite-sample experiment."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np


def unit_center(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=0, keepdims=True)
    return x / np.sqrt((x * x).mean(axis=0, keepdims=True))


def conditional_mean(y: np.ndarray, keep: tuple[int, ...], d: int) -> np.ndarray:
    return y.mean(axis=tuple(i for i in range(d) if i not in keep))


def main() -> None:
    rng = np.random.default_rng(629141)
    n, d = 7, 4
    # The simulator chooses arbitrary scalar response shapes. The recovery
    # functions below receive the output tensor and coordinate axes only.
    response = [unit_center(rng.normal(size=n)) for _ in range(d)]
    axes = np.indices((n,) * d).reshape(d, -1).T
    true = np.column_stack([response[i][axes[:, i]] for i in range(d)])
    additive = np.column_stack([
        unit_center(np.arange(n, dtype=float))[axes[:, i]] for i in range(d)
    ]) @ np.array([0.3, -0.6, 0.1, 0.4])
    # A disconnected graph, and only one scalar observation. Its aggregate
    # mixing matrix for the two observed interactions is rank one.
    observed_edges = {(0, 1), (2, 3)}
    y = (additive + true[:, 0] * true[:, 1]
         + 1.7 * true[:, 2] * true[:, 3]).reshape((n,) * d + (1,))
    mean_y = y.mean(axis=tuple(range(d)))
    singles = [conditional_mean(y, (i,), d) for i in range(d)]
    pairs = {}
    for i, j in combinations(range(d), 2):
        cij = conditional_mean(y, (i, j), d)
        pairs[i, j] = cij - singles[i][:, None, :] - singles[j][None, :, :] + mean_y
    estimated = []
    eigenvalues = []
    operators = []
    for i in range(d):
        k = np.zeros((n, n))
        for j in range(d):
            if i == j:
                continue
            m = pairs[min(i, j), max(i, j)]
            if i > j:
                m = m.transpose(1, 0, 2)
            # First /n is partner integration; second /n is the matrix
            # representation of the integral operator on the i coordinate.
            k += np.einsum("svc,tvc->st", m, m) / (n * n)
        val, vec = np.linalg.eigh(k)
        q = np.sqrt(n) * vec[:, -1]
        q = unit_center(q)
        estimated.append(q)
        eigenvalues.append(val)
        operators.append(k)

    correlations = [float(abs(np.mean(response[i] * estimated[i]))) for i in range(d)]
    errors = {}
    for i, j in combinations(range(d), 2):
        target = true[:, i] * true[:, j]
        feature = estimated[i][axes[:, i]] * estimated[j][axes[:, j]]
        w = np.mean(target * feature) / np.mean(feature * feature)
        errors[f"{i+1},{j+1}"] = float(np.mean((target - w * feature) ** 2))

    # A copied pretext scalar cannot read out any absent edge. Retained
    # primitive and additive features also cannot remove that orthogonality.
    y_centered = y.reshape(-1) - y.mean()
    missing = [ij for ij in combinations(range(d), 2) if ij not in observed_edges]
    copied_target_errors = []
    for i, j in missing:
        target = true[:, i] * true[:, j]
        copied_target_errors.append(float(1 - np.mean(y_centered * target)**2 / np.mean(y_centered**2)))

    # Independent verification of the tensor-product projection identity.
    q0 = response[0]
    q1 = response[1]
    alternate0 = unit_center(rng.normal(size=n))
    alternate0 -= np.mean(alternate0 * q0) * q0
    alternate0 /= np.sqrt(np.mean(alternate0**2))
    alternate1 = unit_center(rng.normal(size=n))
    alternate1 -= np.mean(alternate1 * q1) * q1
    alternate1 /= np.sqrt(np.mean(alternate1**2))
    angles = (0.37, 0.61)
    approximate0 = np.cos(angles[0]) * q0 + np.sin(angles[0]) * alternate0
    approximate1 = np.cos(angles[1]) * q1 + np.sin(angles[1]) * alternate1
    product = np.outer(q0, q1)
    approximate_product = np.outer(approximate0, approximate1)
    beta = np.mean(product * approximate_product)
    actual_risk = np.mean((product - beta * approximate_product)**2)
    predicted_risk = 1 - np.cos(angles[0])**2 * np.cos(angles[1])**2

    # A sharp direct reconstruction-to-unseen-edge guarantee. Perturb only
    # coordinate 0; it has incident observed signal c_0=1. Coordinate 2 has
    # c_2=1.7^2. The absent (0,2) target error must equal L/min(c_0,c_2).
    perturbed = list(response)
    perturbed[0] = approximate0
    true_obs = true[:, 0] * true[:, 1] + 1.7 * true[:, 2] * true[:, 3]
    obs_bank = np.column_stack([
        perturbed[0][axes[:, 0]] * perturbed[1][axes[:, 1]],
        perturbed[2][axes[:, 2]] * perturbed[3][axes[:, 3]],
    ])
    observation_coefficients = obs_bank.T @ true_obs / len(true_obs)
    shared_pretext_error = np.mean((true_obs-obs_bank @ observation_coefficients)**2)
    missing_target = true[:, 0] * true[:, 2]
    missing_feature = perturbed[0][axes[:, 0]] * perturbed[2][axes[:, 2]]
    missing_coefficient = np.mean(missing_target * missing_feature)
    missing_risk = np.mean((missing_target-missing_coefficient*missing_feature)**2)
    missing_bound = shared_pretext_error / min(1, 1.7**2)
    assert abs(missing_risk-missing_bound) < 1e-12

    # Check the local covariance/subspace stability statement using a
    # centered rank-one perturbation so constants cannot contaminate modes.
    perturbation_checks = []
    center = np.eye(n) - np.ones((n, n)) / n
    for i, k in enumerate(operators):
        gap = eigenvalues[i][-1]
        perturb = rng.normal(size=(n, n))
        perturb = center @ ((perturb + perturb.T) / 2) @ center
        perturb *= 0.1 * gap / np.linalg.norm(perturb, 2)
        delta = np.linalg.norm(perturb, 2)
        _, vec = np.linalg.eigh(k + perturb)
        qhat = np.sqrt(n) * vec[:, -1]
        residual = 1 - np.mean(response[i] * qhat)**2
        bound = 4 * delta**2 / gap**2
        assert residual <= bound + 1e-12
        perturbation_checks.append({"delta": float(delta), "gap": float(gap),
                                    "projection_error": float(residual), "bound": float(bound)})

    # Verify observation error >= alpha * total hidden-interaction error
    # algebraically for random linear subspaces of orthonormal target modes.
    m, head_width, outputs = 8, 3, 12
    decoder = rng.normal(size=(outputs, m))
    orthogonal, _ = np.linalg.qr(rng.normal(size=(m, head_width)))
    residual_cov = np.eye(m) - orthogonal @ orthogonal.T
    alpha = np.linalg.eigvalsh(decoder.T @ decoder)[0]
    observation_error = np.trace(decoder @ residual_cov @ decoder.T)
    lower_bound = alpha * np.trace(residual_cov)
    assert observation_error >= lower_bound - 1e-12

    # A finite product-channel check: singular/eigenvalues of an independent
    # product channel are products of coordinate-channel eigenvalues.
    grid = np.arange(n)
    mode1 = np.sqrt(2) * np.cos(2 * np.pi * grid / n)
    mode2 = np.sqrt(2) * np.sin(2 * np.pi * grid / n)
    kernel_a = (np.ones((n, n)) + 0.25 * np.outer(mode1, mode1)
                + 0.10 * np.outer(mode2, mode2)) / n
    kernel_b = (np.ones((n, n)) + 0.20 * np.outer(mode1, mode1)
                + 0.15 * np.outer(mode2, mode2)) / n
    assert kernel_a.min() >= 0 and kernel_b.min() >= 0
    product_spectrum = np.linalg.eigvalsh(np.kron(kernel_a, kernel_b))
    predicted_spectrum = np.sort(np.outer(np.linalg.eigvalsh(kernel_a),
                                          np.linalg.eigvalsh(kernel_b)).reshape(-1))

    assert min(correlations) > 1 - 1e-12
    assert max(errors.values()) < 1e-24
    assert abs(actual_risk - predicted_risk) < 1e-12
    assert np.max(abs(product_spectrum - predicted_spectrum)) < 1e-12
    result = {
        "status": "exact finite-grid/algebra checks; no trained JEPA or finite-sample claim",
        "population_grid_size": n**d,
        "observed_edge_count": len(observed_edges),
        "scalar_observation_count": 1,
        "univariate_absolute_correlations": correlations,
        "all_pair_population_mse": errors,
        "copied_scalar_missing_pair_mse": copied_target_errors,
        "projection_identity": {"computed": float(actual_risk), "formula": float(predicted_risk)},
        "sharp_shared_reconstruction_to_absent_edge": {
            "population_pretext_mean_error": float(shared_pretext_error),
            "absent_pair_linear_risk": float(missing_risk),
            "upper_bound": float(missing_bound),
        },
        "perturbation_checks": perturbation_checks,
        "observation_accessibility_bound": {"actual_excess": float(observation_error),
                                             "lower_bound": float(lower_bound), "alpha": float(alpha)},
        "product_channel_max_spectrum_error": float(np.max(abs(product_spectrum-predicted_spectrum))),
    }
    path = Path(__file__).with_name("checks.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
