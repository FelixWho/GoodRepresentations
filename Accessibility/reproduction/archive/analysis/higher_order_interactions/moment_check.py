"""Reproduce a label-free Hermite cross-moment recovery sanity check.

The representation is constructed as U = Q Z. This is not a trained JEPA result.
Ground truth Q/Z enter data generation and evaluation only. The fitted estimator
uses one fixed observed scalar t, a fixed random v, and the observed U samples.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate_axes(eigenvectors, q):
    # Permutations and signs are unidentifiable; match them for evaluation only.
    corr = eigenvectors.T @ q
    ii, jj = linear_sum_assignment(-np.abs(corr))
    qest = np.empty_like(q)
    for k, j in zip(ii, jj):
        qest[:, j] = np.sign(corr[k, j]) * eigenvectors[:, k]
    rotation = qest.T @ q
    product_errors = [
        2 - 2 * (rotation[i, i] * rotation[j, j] + rotation[i, j] * rotation[j, i])
        for i in range(q.shape[0]) for j in range(i + 1, q.shape[0])
    ]
    return {
        "mcc": float(np.mean(np.abs(np.diag(rotation)))),
        "mean_product_mse": float(np.mean(product_errors)),
    }


def contract_estimate(u, t, v):
    n, d = u.shape
    uv = u @ v
    matrix = u.T @ (u * (t * uv)[:, None]) / n
    matrix -= np.mean(t * uv) * np.eye(d)
    etu = np.mean(t[:, None] * u, axis=0)
    matrix -= np.outer(etu, v) + np.outer(v, etu)
    return matrix


def main():
    rng = np.random.default_rng(260521)
    d = 4
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    beta = np.array([.12, .16, .20, .24])
    weights = np.array([1., 1.3, 1.7, 2.1])
    v = rng.normal(size=d)
    v /= np.linalg.norm(v)
    lam = 6 * beta * weights
    m0 = q @ np.diag(lam * (q.T @ v)) @ q.T
    vals, eigvecs = np.linalg.eigh(m0)
    gap = float(np.min(np.diff(vals)))
    result = {
        "description": "Oracle frozen U=QZ; fitted moment estimator has no factor labels.",
        "seed": 260521,
        "d": d,
        "beta": beta.tolist(),
        "observed_scalar_weights": weights.tolist(),
        "q_for_reproducibility_only": q.tolist(),
        "fixed_random_v": v.tolist(),
        "population_eigenvalues": vals.tolist(),
        "population_min_eigengap": gap,
        "population_recovery": evaluate_axes(eigvecs, q),
        "sample_results": [],
    }
    for n in [10000, 100000, 1000000]:
        z = rng.standard_normal((n, d))
        u = z @ q.T
        base = (z + beta * (z ** 3 - 3 * z)) @ weights
        interaction = z[:, 0] * z[:, 1] + .7 * z[:, 2] * z[:, 3]
        for gamma in [0., 1., 3.]:
            t = base + gamma * interaction
            estimate = contract_estimate(u, t, v)
            _, vectors = np.linalg.eigh(estimate)
            metrics = evaluate_axes(vectors, q)
            result["sample_results"].append({
                "n": n,
                "quadratic_interaction_strength": gamma,
                "moment_operator_error": float(np.linalg.norm(estimate - m0, 2)),
                **metrics,
            })

    # An out-of-model term epsilon * Z1*Z2*Z3 creates mixed third-order moments.
    # This is a population negative control, with no stochastic estimation error.
    v2 = np.array([.2, -.3, .5, .7])
    v2 /= np.linalg.norm(v2)
    def population_contraction(vv, epsilon):
        w = q.T @ vv
        c = np.zeros((d, d))
        c[0, 1] = c[1, 0] = w[2]
        c[0, 2] = c[2, 0] = w[1]
        c[1, 2] = c[2, 1] = w[0]
        return q @ (np.diag(lam * w) + epsilon * c) @ q.T
    result["third_order_contamination"] = []
    for epsilon in [0., .01, .1, 1.]:
        first = population_contraction(v, epsilon)
        second = population_contraction(v2, epsilon)
        _, vectors = np.linalg.eigh(first)
        heldout = vectors.T @ second @ vectors
        heldout -= np.diag(np.diag(heldout))
        result["third_order_contamination"].append({
            "epsilon": epsilon,
            "heldout_contraction_offdiagonal_frobenius": float(np.linalg.norm(heldout)),
            "commutator_frobenius": float(np.linalg.norm(first @ second - second @ first)),
            **evaluate_axes(vectors, q),
        })
    path = Path(__file__).with_name("moment_check_results.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: val for k, val in result.items() if k != "q_for_reproducibility_only"}, indent=2))


if __name__ == "__main__":
    main()
