"""Deterministic two-variance sweeps; no unrestricted global optimality claim."""

import argparse
import csv
from itertools import product
from pathlib import Path

from objective import Model, certificate, optimize_two_variances, two_variance_objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", nargs="+", type=int, default=[64, 128, 512])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256, 512, 1024, 2048])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[.01, .02, .05, .1, .2, .4, .6])
    parser.add_argument("--fractions", nargs="+", type=float, default=[.5])
    parser.add_argument("--rho-good", nargs="+", type=float, default=[.6])
    parser.add_argument("--rho-bad", nargs="+", type=float, default=[.2])
    parser.add_argument("--order", type=int, default=96)
    parser.add_argument("--output", type=Path, default=Path("SIGReg/results/sweep.csv"))
    args = parser.parse_args()
    rows = []
    for d, n, lam, alpha, rg, rb in product(args.dimensions, args.batch_sizes, args.lambdas,
                                          args.fractions, args.rho_good, args.rho_bad):
        r = round(d*alpha)
        if abs(r-d*alpha) > 1e-8:
            parser.error(f"fraction {alpha} does not give an integer rank at d={d}")
        model = Model(d, r, n, lam, rg, rb)
        cert = certificate(model)
        for method in ["random", "spectral"]:
            solution = optimize_two_variances(model, method, args.order)
            s = [solution["s_good"], solution["s_bad"]]
            check = two_variance_objective(s, model, method, args.order*2)[0]
            rows.append(dict(d=d, r=r, N=n, N_over_d=n/d, lam=lam, alpha=alpha,
                rho_good=rg, rho_bad=rb, method=method,
                s_good=s[0], s_bad=s[1], effective_rank=solution["effective_rank"],
                objective=solution["objective"], kkt_residual=solution["kkt_residual"],
                quadrature_difference=abs(check-solution["objective"]),
                bad_variance_derivative=solution["gradient"][1],
                collapse_certified=cert["collapse_certified"],
                spectral_full_rank_certified=cert["spectral_full_rank_certified"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} fits to {args.output}; max quadrature difference in full-objective units "
          f"{max(row['quadrature_difference'] for row in rows):.3g}; "
          f"max projected-gradient residual (objective units per variance unit) "
          f"{max(row['kkt_residual'] for row in rows):.3g}; field definitions: SIGReg/docs/METRICS.md")


if __name__ == "__main__":
    main()
