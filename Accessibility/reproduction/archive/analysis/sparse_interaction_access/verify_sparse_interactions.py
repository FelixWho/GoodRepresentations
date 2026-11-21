"""Analytic population checks for sparse interaction accessibility.

This samples rotations, not data points and not trained neural encoders. For each
rotation it calculates exact Gaussian population risks. The first two columns
of a Gaussian QR factor have the required Haar-Stiefel distribution, up to
column signs; all quantities evaluated here are invariant to those signs.

Run: python analysis/sparse_interaction_access/verify_sparse_interactions.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


SEED = 8491
DIMENSIONS = [8, 16, 32, 64, 128]
ROTATIONS_PER_DIMENSION = 400


def calculate_rotation_statistics() -> list[dict]:
    # Preserve this dimension order: the d=32 result in the investigation used
    # one RNG stream after the d=8 and d=16 draws.
    rng = np.random.default_rng(SEED)
    results = []
    for d in DIMENSIONS:
        sparse_risks = []
        fixed_two_risks = []
        best_two_risks = []
        max_energy_error = 0.0
        max_rank_two_identity_error = 0.0
        i, j = np.triu_indices(d, 1)
        for _ in range(ROTATIONS_PER_DIMENSION):
            q, _ = np.linalg.qr(rng.normal(size=(d, 2)))
            a, b = q[:, 0], q[:, 1]
            diagonal = np.sqrt(2.0) * a * b
            off_diagonal = a[i] * b[j] + a[j] * b[i]
            coefficient_energy = np.sort(
                np.concatenate([diagonal**2, off_diagonal**2])
            )[::-1]
            max_energy_error = max(
                max_energy_error, abs(float(coefficient_energy.sum()) - 1.0)
            )
            sparse_risks.append(
                [1.0 - coefficient_energy[:s].sum() for s in [1, 4, 16, d]]
            )

            aa, bb, ab = a * a, b * b, a * b
            # Exhaust all two-coordinate subsets. The conditional expectation
            # is already the best among ALL measurable readouts of a subset.
            captured = (
                (aa[i] + aa[j]) * (bb[i] + bb[j])
                + (ab[i] + ab[j]) ** 2
            )
            best_two_risks.append(1.0 - captured.max())
            fixed_two_risks.append(
                1.0
                - (aa[0] + aa[1]) * (bb[0] + bb[1])
                - (ab[0] + ab[1]) ** 2
            )
            # Algebraic rank-two identity: M=(ab^T+ba^T)/2, Var(U^T M U)=1.
            matrix = (np.outer(a, b) + np.outer(b, a)) / 2.0
            max_rank_two_identity_error = max(
                max_rank_two_identity_error,
                abs(float(2.0 * np.sum(matrix * matrix)) - 1.0),
                abs(float(np.trace(matrix))),
            )

        fixed = np.asarray(fixed_two_risks)
        fixed_expected = 1.0 - 2.0 * (3.0 * d - 2.0) / (
            d * (d - 1.0) * (d + 2.0)
        )
        fixed_se = float(fixed.std(ddof=1) / np.sqrt(len(fixed)))
        assert max_energy_error < 1e-10
        assert max_rank_two_identity_error < 1e-10
        assert abs(float(fixed.mean()) - fixed_expected) < 6 * fixed_se + 1e-12
        results.append(
            {
                "d": d,
                "quadratic_dictionary_size": d * (d + 1) // 2,
                "rotations": ROTATIONS_PER_DIMENSION,
                "sparse_budgets": [1, 4, 16, d],
                "mean_optimal_sparse_population_mse": np.mean(
                    sparse_risks, axis=0
                ).tolist(),
                "best_two_coordinate_population_mse_mean": float(
                    np.mean(best_two_risks)
                ),
                "fixed_two_coordinate_population_mse_mean": float(fixed.mean()),
                "fixed_two_coordinate_population_mse_expectation": fixed_expected,
                "fixed_two_coordinate_monte_carlo_standard_error": fixed_se,
                "fixed_two_coordinate_mean_z_score": (
                    float(fixed.mean()) - fixed_expected
                )
                / fixed_se,
                "max_hermite_energy_identity_error": max_energy_error,
                "max_rank_two_identity_error": max_rank_two_identity_error,
                "unrestricted_rank_two_population_mse": 0.0,
                "disentangled_one_term_population_mse": 0.0,
            }
        )
    return results


def check_pair_error_bound() -> dict:
    """Check exact orthogonal-code product-error bound on Givens rotations."""
    rng = np.random.default_rng(8492)
    d = 32
    i, j = np.triu_indices(d, 1)
    max_violation = -float("inf")
    max_average_violation = -float("inf")
    trials = 80
    for trial in range(trials):
        a = np.eye(d)
        scale = [0.02, 0.1, 0.3, 0.8][trial % 4]
        for _ in range(2 * d):
            first, second = rng.choice(d, size=2, replace=False)
            theta = rng.normal(scale=scale)
            cosine, sine = np.cos(theta), np.sin(theta)
            first_row, second_row = a[first].copy(), a[second].copy()
            a[first] = cosine * first_row - sine * second_row
            a[second] = sine * first_row + cosine * second_row
        assert np.max(np.abs(a @ a.T - np.eye(d))) < 1e-10
        delta_squared = np.sum((a - np.eye(d)) ** 2, axis=1)
        pair_errors = 2.0 - 2.0 * (
            a[i, i] * a[j, j] + a[i, j] * a[j, i]
        )
        pair_bounds = 2.0 * (delta_squared[i] + delta_squared[j])
        max_violation = max(max_violation, float(np.max(pair_errors - pair_bounds)))
        max_average_violation = max(
            max_average_violation,
            float(np.mean(pair_errors) - 4.0 * np.mean(delta_squared)),
        )
    assert max_violation < 1e-10
    assert max_average_violation < 1e-10
    return {
        "seed": 8492,
        "dimension": d,
        "rotations_checked": trials,
        "givens_rotations_per_trial": 2 * d,
        "angle_standard_deviations": [0.02, 0.1, 0.3, 0.8],
        "maximum_pair_error_minus_bound": max_violation,
        "maximum_mean_pair_error_minus_four_mean_primitive_error": max_average_violation,
        "all_checks_passed": True,
    }


def main() -> None:
    payload = {
        "description": "Exact Gaussian population formulas evaluated over sampled rotations; not neural training.",
        "numpy_version": np.__version__,
        "main_seed": SEED,
        "dimension_order": DIMENSIONS,
        "rotations_per_dimension": ROTATIONS_PER_DIMENSION,
        "target": "Y = Z_1 Z_2, Z ~ N(0, I_d), U = QZ",
        "rotation_results": calculate_rotation_statistics(),
        "approximate_alignment_bound_check": check_pair_error_bound(),
    }
    destination = Path(__file__).with_name("results.json")
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    d32 = next(row for row in payload["rotation_results"] if row["d"] == 32)
    print(json.dumps({"d32": d32, "bound_check": payload["approximate_alignment_bound_check"], "saved": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
