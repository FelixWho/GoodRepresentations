"""Recompute the theorem constants and deterministic two-variance benchmark."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.optimize import minimize_scalar

from objective import EppsPulley, Model, certificate, optimize_two_variances, restricted_asymptotic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("SIGReg/results/audit.json"))
    args = parser.parse_args()
    model = Model()
    ep = EppsPulley(model.n)
    report = dict(model=asdict(model), certificate=certificate(model),
                  restricted_asymptotic=restricted_asymptotic(model),
                  regularizer_only_isotropic_variance=float(minimize_scalar(
                      ep, bounds=(0, 1), method="bounded", options={"xatol": 1e-13}).x),
                  continuous_baseline=float(ep.continuous(1)),
                  continuous_half_rank_coefficient=float(np.sqrt(2*np.pi)/(2*3**1.5)),
                  restricted={},
                  asymptotic_convergence=[],
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__))
    for method in ["random", "spectral"]:
        report["restricted"][method] = optimize_two_variances(model, method)
        coarse = optimize_two_variances(model, method, order=48)
        report["restricted"][method]["quadrature_48_96_objective_difference"] = abs(
            coarse["objective"]-report["restricted"][method]["objective"])
    for d in [64, 512, 4096, 32768]:
        setting = Model(d=d, r=d//2, n=4*d)
        fit = optimize_two_variances(setting)
        report["asymptotic_convergence"].append(dict(d=d, N_over_d=4,
            s_bad=fit["s_bad"], s_good=fit["s_good"], **restricted_asymptotic(setting)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
