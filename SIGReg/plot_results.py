"""Render saved experiment outputs; plotting never launches training."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sigreg-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"random": "#147d92", "spectral": "#c26031"}


def plot_training(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    runs = [json.loads((directory / name).read_text()) for name in manifest["runs"]]
    batch_sizes = sorted({run["model"]["n"] for run in runs})
    summary = []
    for n in batch_sizes:
        selected = [run for run in runs if run["model"]["n"] == n]
        d = selected[0]["model"]["d"]
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
        for method in ["random", "spectral"]:
            group = [run for run in selected if run["method"] == method]
            if not group:
                continue
            color = COLORS[method]
            metrics = ["variance_good", "variance_bad", "effective_rank",
                       "random_objective", "spectral_objective", "random_objective_se"]
            row = dict(d=d, N=n, method=method, seeds=len(group))
            for metric in metrics:
                values = [run["final"][metric] for run in group]
                row[metric+"_mean"] = float(np.mean(values))
                row[metric+"_sd"] = float(np.std(values, ddof=1)) if len(values)>1 else 0
            summary.append(row)
            for index, run in enumerate(group):
                history = run["history"]
                steps = [entry["step"] for entry in history]
                label = method if index == 0 else None
                for axis, key in [(axes[0, 0], method+"_objective"),
                                  (axes[0, 1], "alignment"),
                                  (axes[0, 2], method+"_regularizer"),
                                  (axes[1, 0], "effective_rank")]:
                    axis.plot(steps, [entry[key] for entry in history], color=color,
                              label=label, alpha=.75, linewidth=1.6)
                axes[1, 1].plot(steps, [entry["variance_good"] for entry in history],
                               color=color, label=f"{method}: stronger" if index==0 else None)
                axes[1, 1].plot(steps, [entry["variance_bad"] for entry in history],
                               color=color, linestyle="--",
                               label=f"{method}: weaker" if index==0 else None)
                axes[1, 2].semilogy(np.arange(1, d+1), np.maximum(run["final"]["eigenvalues"], 1e-16),
                                   color=color, label=label, alpha=.75)
            benchmark = next(b for b in manifest["benchmarks"] if b["model"]["n"] == n)
            axes[0, 0].axhline(benchmark["restricted"][method]["objective"],
                              color=color, linestyle=":", linewidth=1.2)
        for axis, title, ylabel in zip(axes.flat,
                ["Full expected loss (own method)", "View agreement", "Gaussianity statistic (own method)",
                 "Population participation ratio", "Retained input-factor variance", "Population covariance spectrum"],
                [r"$J=A+\beta R$ (objective units; lower is better)",
                 "A = view-to-view MSE / 4\n(squared representation units; lower is better)",
                 "R = batch-scaled Epps–Pulley statistic\n(unweighted; lower is better)",
                 f"Participation ratio (effective directions, 0–{d})",
                 r"$V_g, V_b$ (squared representation units)",
                 "Covariance eigenvalue (squared representation units; log scale)"]):
            axis.set_title(title, fontsize=11)
            axis.set_ylabel(ylabel, fontsize=9)
            axis.set_xlabel("Training step" if axis is not axes[1, 2] else "Ordered eigenvalue index")
            axis.grid(alpha=.2)
        axes[0, 0].legend(fontsize=9)
        axes[1, 1].legend(fontsize=8)
        axes[1, 0].set_ylim(0, d*1.05)
        axes[1, 1].axhline(1, color="gray", linestyle=":", linewidth=.8)
        axes[1, 2].axhline(1, color="gray", linestyle=":", linewidth=.8)
        fig.suptitle(f"Unrestricted linear encoder | d={d}, N={n} | "
                     f"{selected[0]['loss_mode']} training\n"
                     "Each line is a seed; dotted objective lines are restricted two-variance benchmarks",
                     fontsize=13)
        fig.supxlabel("β = λ / (1 − λ); J is a composite loss, not plain MSE or MAE. "
                      "Variance 1: orthogonal-encoder baseline; near 0: suppression.\n"
                      "Higher participation ratio: more evenly spread variance, not prediction accuracy. "
                      "Spectrum display floor: 1e−16. Metric definitions: SIGReg/docs/METRICS.md",
                      fontsize=9)
        for suffix in ["png", "pdf"]:
            fig.savefig(directory / f"diagnostics_n{n}.{suffix}", dpi=180)
        plt.close(fig)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


def plot_sweep(filename):
    with filename.open() as handle:
        rows = list(csv.DictReader(handle))
    # Keep separate figures for each correlation/fraction setting.
    settings = sorted({(row["alpha"], row["rho_good"], row["rho_bad"]) for row in rows})
    for alpha, rg, rb in settings:
        subset = [row for row in rows if (row["alpha"], row["rho_good"], row["rho_bad"]) == (alpha, rg, rb)]
        dimensions = sorted({int(row["d"]) for row in subset})
        fig, axes = plt.subplots(2, len(dimensions), figsize=(4.5*len(dimensions), 7.5),
                                 squeeze=False, layout="constrained")
        for column, d in enumerate(dimensions):
            for j, method in enumerate(["random", "spectral"]):
                group = [row for row in subset if int(row["d"]) == d and row["method"] == method]
                ns = sorted({int(row["N"]) for row in group})
                lambdas = sorted({float(row["lam"]) for row in group})
                values = np.full((len(lambdas), len(ns)), np.nan)
                certified = np.zeros_like(values, dtype=bool)
                for row in group:
                    y, x = lambdas.index(float(row["lam"])), ns.index(int(row["N"]))
                    values[y, x] = float(row["s_bad"])
                    certified[y, x] = row["collapse_certified"] == "True"
                axis = axes[j, column]
                im = axis.imshow(values, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis")
                if method == "random":
                    yy, xx = np.where(certified)
                    axis.scatter(xx, yy, marker="x", s=20, color="white", linewidths=.8)
                axis.set_xticks(range(len(ns)), [f"{n/d:g}" for n in ns], rotation=45)
                axis.set_yticks(range(len(lambdas)), [f"{v:g}" for v in lambdas])
                axis.set_xlabel("Batch size / dimension, N / d (dimensionless)")
                axis.set_ylabel("Regularization weight λ")
                axis.set_title(f"{method}, d={d}")
        fig.colorbar(im, ax=axes,
                     label="Weaker-factor variance s_b (squared representation units)", shrink=.85)
        fig.suptitle(f"Two-variance numerical solutions | α={alpha}, ρg={rg}, ρb={rb}\n"
                     "White ×: sufficient theorem condition for every global linear minimizer",
                     fontsize=12)
        fig.supxlabel("Color is retained variance, not MSE/MAE or a percentage. "
                      "0: weaker factors suppressed; 1: orthogonal-encoder baseline.\n"
                      "Restricted two-variance fits; no seed averaging. Metric definitions: SIGReg/docs/METRICS.md",
                      fontsize=10)
        stem = filename.with_name(f"{filename.stem}_a{alpha}_g{rg}_b{rb}")
        for suffix in ["png", "pdf"]:
            fig.savefig(str(stem)+"."+suffix, dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--sweep", type=Path)
    args = parser.parse_args()
    if not args.training and not args.sweep:
        parser.error("Choose --training and/or --sweep")
    if args.training:
        plot_training(args.training)
    if args.sweep:
        plot_sweep(args.sweep)


if __name__ == "__main__":
    main()
