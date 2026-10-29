"""Precise paired-direction comparison with the restricted two-variance witness."""

import argparse
import json
from pathlib import Path

import numpy as np

from objective import EppsPulley, Model, optimize_two_variances


def compare(filename, directions=262144):
    run = json.loads(filename.read_text())
    model = Model(**run["model"])
    w = np.load(filename.with_suffix(".npz"))["W"]
    fitted = optimize_two_variances(model, "random")
    eigenvalues = np.linalg.svd(w, compute_uv=False)**2
    reference = np.sort(np.r_[np.full(model.r, fitted["s_good"]),
                              np.full(model.d-model.r, fitted["s_bad"] )])[::-1]
    align = float((w[:, :model.r]**2).sum()*model.costs[0]/model.d
                  +(w[:, model.r:]**2).sum()*model.costs[1]/model.d)
    reference_align = float(model.alpha*model.costs[0]*fitted["s_good"]
                            +(1-model.alpha)*model.costs[1]*fitted["s_bad"])
    ep = EppsPulley(model.n)
    evaluation_seed = 901920+run["seed"]
    rng = np.random.default_rng(evaluation_seed)
    differences = []
    for start in range(0, directions, 1024):
        a = rng.normal(size=(min(1024, directions-start), model.d))
        a2 = a*a
        a2 /= a2.sum(axis=1, keepdims=True)
        differences.append(model.beta*(ep(a2 @ eigenvalues)-ep(a2 @ reference)))
    differences = np.concatenate(differences)
    gap = align-reference_align+float(differences.mean())
    se = float(differences.std(ddof=1)/np.sqrt(directions))
    weak = w[:, model.r:]
    scale = float(np.abs(weak).max())
    # Squaring tiny float64 entries can underflow. Report a scale-stable log moment.
    log_variance = None if scale==0 else float(2*np.log10(scale)+np.log10(np.sum((weak/scale)**2)/(model.d-model.r)))
    return dict(checkpoint=filename.name, directions=directions, evaluation_seed=evaluation_seed,
                restricted_benchmark=fitted, paired_objective_difference=gap,
                paired_standard_error=se, ci95=[gap-1.96*se, gap+1.96*se],
                estimated_objective=fitted["objective"]+gap,
                weak_maximum_absolute_weight=scale, weak_nonzero_entries=int(np.count_nonzero(weak)),
                log10_weak_group_variance=log_variance,
                interpretation="Comparison with a feasible restricted witness, not an unrestricted optimality certificate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--directions", type=int, default=262144)
    parser.add_argument("--output", type=Path, default=Path("SIGReg/results/empirical_campaign/paired_benchmarks.json"))
    args = parser.parse_args()
    if args.directions < 2:
        parser.error("At least two directions required")
    results = [compare(filename, args.directions) for filename in args.checkpoints]
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print("Delta J = trained minus restricted random-slice objective (positive favors benchmark); "
          "J = view-to-view MSE/4 + beta * batch-scaled Epps-Pulley statistic, beta=lambda/(1-lambda). "
          "+/- is one directional Monte Carlo SE in J units. log10 Vb is the base-10 log of "
          "weaker-factor variance, not a loss. See SIGReg/docs/METRICS.md.")
    for result in results:
        print(f"{result['checkpoint']}: ΔJ={result['paired_objective_difference']:.9g} "
              f"± {result['paired_standard_error']:.3g} (SE), "
              f"log10 Vb={result['log10_weak_group_variance']}")


if __name__ == "__main__":
    main()
