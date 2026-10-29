"""Independent held-out check using complex empirical characteristic functions.

This deliberately does not call the training loss or sampled-view helpers.
The observations are independent batches of paired latent Gaussian objects.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from objective import Model, evaluate_matrix


def validate(directory, group="anchor", seed=0, batches=2048, slices=64):
    runs = [json.loads((directory/f"{group}_{method}_seed{seed}.json").read_text())
            for method in ["random", "spectral"]]
    model = Model(**runs[0]["model"])
    matrices = [np.load(directory/f"{group}_{method}_seed{seed}.npz")["W"]
                for method in ["random", "spectral"]]
    eigensystems = [np.linalg.eigh(w @ w.T)[1] for w in matrices]
    references = [evaluate_matrix(w, model, directions=262144, seed=891001)
                  for w in matrices]
    rng = np.random.default_rng(731901)
    rho = np.r_[np.full(model.r, model.rho_good), np.full(model.d-model.r, model.rho_bad)]
    # Explicit independent implementation of the official quadrature.
    frequencies = np.arange(17)*3/16
    target = np.exp(-frequencies**2/2)
    weights = np.r_[1., np.full(15, 2.), 1.]*(3/16)*target
    observed = []
    view_correlations = []
    for start in range(0, batches, 8):
        size = min(8, batches-start)
        shared = rng.normal(size=(size, 1, model.n, model.d))
        noise = rng.normal(size=(size, 2, model.n, model.d))
        views = np.sqrt(rho)*shared + np.sqrt(1-rho)*noise
        products = (views[:, 0]*views[:, 1]).mean(axis=1)
        view_correlations.extend(np.column_stack((products[:, :model.r].mean(axis=1),
                                                  products[:, model.r:].mean(axis=1))))
        random_a = rng.normal(size=(size, model.d, slices))
        random_a /= np.linalg.norm(random_a, axis=1, keepdims=True)
        eigen_indices = rng.integers(model.d, size=(size, slices))
        measurements = np.empty((size, 2, 2))
        for trained, (w, eigenvectors) in enumerate(zip(matrices, eigensystems)):
            z = views @ w.T
            align = np.mean((z[:, 0]-z[:, 1])**2, axis=(1, 2))/4
            eigen_a = eigenvectors[:, eigen_indices].transpose(1, 0, 2)
            for evaluated, directions in enumerate([random_a, eigen_a]):
                projected = np.einsum("bvnd,bds->bvns", z, directions, optimize=True)
                cf = np.exp(1j*projected[..., None]*frequencies).mean(axis=2)
                statistic = model.n*(np.abs(cf-target)**2 @ weights).mean(axis=(1, 2))
                measurements[:, trained, evaluated] = align + model.beta*statistic
        observed.append(measurements)
    observed = np.concatenate(observed)
    correlations = np.array(view_correlations)
    report = dict(group=group, seed=seed, batches=batches, slices=slices,
                  source="independent paired data and complex empirical characteristic functions",
                  observed_correlations=correlations.mean(axis=0).tolist(),
                  observed_correlation_se=(correlations.std(axis=0, ddof=1)/np.sqrt(batches)).tolist(),
                  comparisons=[])
    for trained, trained_name in enumerate(["random", "spectral"]):
        for evaluated, evaluated_name in enumerate(["random", "spectral"]):
            values = observed[:, trained, evaluated]
            se = float(values.std(ddof=1)/np.sqrt(batches))
            reference = references[trained][evaluated_name+"_objective"]
            reference_se = references[trained]["random_objective_se"] if evaluated_name=="random" else 0
            z_score = (float(values.mean())-reference)/np.hypot(se, reference_se)
            report["comparisons"].append(dict(trained=trained_name, evaluated=evaluated_name,
                empirical_mean=float(values.mean()), empirical_se=se,
                analytic_mean=reference, analytic_se=reference_se,
                difference_in_combined_standard_errors=float(z_score)))
    differences = observed[:, 0, 0]-observed[:, 1, 0]
    report["paired_random_objective_difference"] = dict(mean=float(differences.mean()),
        se=float(differences.std(ddof=1)/np.sqrt(batches)))
    report["all_within_five_standard_errors"] = all(
        abs(row["difference_in_combined_standard_errors"]) < 5 for row in report["comparisons"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("SIGReg/results/empirical_campaign"))
    parser.add_argument("--group", default="anchor")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batches", type=int, default=2048)
    parser.add_argument("--slices", type=int, default=64)
    args = parser.parse_args()
    if min(args.batches, args.slices) < 2:
        parser.error("At least two batches and directions are required")
    result = validate(args.directory, args.group, args.seed, args.batches, args.slices)
    output = args.directory/f"heldout_{args.group}_seed{args.seed}.json"
    output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    if not result["all_within_five_standard_errors"]:
        raise SystemExit("Investigate empirical/analytic discrepancy; see output JSON")


if __name__ == "__main__":
    main()
