"""Exact, small controls for normalization and pair allocation.

These are mathematical counterexamples, not runs on the learned JEPA bases.
All quantities below are analytical population moments. No task labels select
the head. The final errors are evaluator-only calculations.
"""

import itertools
import json
from pathlib import Path

import numpy as np


def normalization_control(sigma=0.05, rho=0.8):
    # U=(B+sigma*G)/sqrt(1+sigma^2), B Rademacher, G independent N(0,1).
    # E[B_a B_b]=rho; G_a,G_b independent; independent coordinate pairs.
    # Bank: psi_1=U_1 U_2, psi_2=He_2(U_1)He_2(U_2)/2.
    # Both have reference Gaussian variance one and factor order two.
    variance_h2 = (2 * sigma**2 + sigma**4) / (1 + sigma**2) ** 2
    code_correlation = rho / (1 + sigma**2)
    actual_variance = np.array([1.0, variance_h2**2])
    actual_cross_covariance = np.array([code_correlation**2, 0.0])
    alignment = 2 * (actual_variance - actual_cross_covariance)
    normalized_alignment = alignment / actual_variance
    reference_choice = int(np.argmin(alignment))
    actual_choice = int(np.argmin(normalized_alignment))
    return {
        "sigma": sigma,
        "rho": rho,
        "actual_variance": actual_variance.tolist(),
        "actual_alignment": alignment.tolist(),
        "actual_normalized_alignment": normalized_alignment.tolist(),
        "reference_normalization_selected_feature": reference_choice + 1,
        "actual_normalization_selected_feature": actual_choice + 1,
        "reference_selected_raw_pair_target_mse": float(reference_choice != 0),
        "actual_selected_raw_pair_target_mse": float(actual_choice != 0),
        "both_features_have_factor_order": 2,
    }


def allocation_control(rhos=(0.25, 0.25, 0.95, 0.95, 0.95), modes=3, per_pair=3):
    # Independent jointly Gaussian coordinate pairs. Orthonormal Hermites
    # satisfy E[h_r(U_i) h_r(U'_i)]=rho_i**r. Pure pair bank has exact covariance I.
    pairs = list(itertools.combinations(range(len(rhos)), 2))
    bank = []
    for i, j in pairs:
        for a in range(1, modes + 1):
            for b in range(1, modes + 1):
                bank.append({"pair": (i, j), "degrees": (a, b), "score": rhos[i]**a * rhos[j]**b})
    width = len(pairs) * per_pair
    global_selected = sorted(range(len(bank)), key=lambda idx: (-bank[idx]["score"], idx))[:width]
    balanced_selected = []
    for pair in pairs:
        indices = [idx for idx, feature in enumerate(bank) if feature["pair"] == pair]
        balanced_selected.extend(sorted(indices, key=lambda idx: (-bank[idx]["score"], idx))[:per_pair])

    def summarize(selected):
        selected = set(selected)
        raw_pair_indices = [idx for idx, feature in enumerate(bank) if feature["degrees"] == (1, 1)]
        return {
            "width": len(selected),
            "alignment_score": sum(bank[idx]["score"] for idx in selected),
            "raw_pair_target_mean_mse": float(np.mean([idx not in selected for idx in raw_pair_indices])),
            "raw_pair_target_worst_mse": float(max(idx not in selected for idx in raw_pair_indices)),
            "all_dictionary_targets_mean_mse": 1 - len(selected) / len(bank),
            "per_pair_feature_counts": {str(pair): sum(bank[idx]["pair"] == pair for idx in selected) for pair in pairs},
        }

    return {"rhos": rhos, "dictionary_size": len(bank), "factor_order": 2,
            "global": summarize(global_selected), "balanced": summarize(balanced_selected)}


def covariance_invariance_control():
    # Same selected subspace under invertible reparameterization of a bank.
    rng = np.random.default_rng(20261122)
    dimension = 6
    x = rng.normal(size=(dimension, dimension))
    covariance = x @ x.T + np.eye(dimension)
    e, v = np.linalg.eigh(covariance)
    square_root = (v * np.sqrt(e)) @ v.T
    inv_square_root = (v / np.sqrt(e)) @ v.T
    y = rng.normal(size=(dimension, dimension))
    y = (y + y.T) / 2
    eig = np.linalg.eigvalsh(y)
    y = y / (2 * np.max(np.abs(eig)))
    difference_covariance = square_root @ (np.eye(dimension) - y) @ square_root

    def selected_rows(cov, diff):
        ce, cv = np.linalg.eigh(cov)
        ic = (cv / np.sqrt(ce)) @ cv.T
        _, ev = np.linalg.eigh(ic @ diff @ ic)
        return ev[:, :2].T @ ic

    rows = selected_rows(covariance, difference_covariance)
    transform = rng.normal(size=(dimension, dimension)) + 3 * np.eye(dimension)
    transformed_rows = selected_rows(transform @ covariance @ transform.T,
                                     transform @ difference_covariance @ transform.T) @ transform
    projection = square_root @ rows.T @ rows @ square_root
    transformed_projection = square_root @ transformed_rows.T @ transformed_rows @ square_root
    error = float(np.max(np.abs(projection - transformed_projection)))
    assert error < 1e-10, error
    return {"max_projection_error_under_invertible_bank_change": error}


if __name__ == "__main__":
    results = {
        "description": "Analytical controls only; not learned-encoder experiments",
        "normalization": normalization_control(),
        "normalization_sweep": [normalization_control(sigma=s) for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)],
        "allocation": allocation_control(),
        "invariance": covariance_invariance_control(),
    }
    assert results["normalization"]["reference_selected_raw_pair_target_mse"] == 1
    assert results["normalization"]["actual_selected_raw_pair_target_mse"] == 0
    assert results["allocation"]["global"]["raw_pair_target_mean_mse"] == 0.4
    assert results["allocation"]["balanced"]["raw_pair_target_mean_mse"] == 0
    output = Path(__file__).with_name("control_results.json")
    output.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
