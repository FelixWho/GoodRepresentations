"""Plot the saved one-parameter X experiment comparisons."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sketching-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ablate_x import CHANGES


TITLES = {
    "baseline": "Baseline: SGD, learning rate 5",
    "dimension_128": "Dimension: 1024 to 128",
    "optimizer_adam": "Optimizer: SGD to Adam",
    "lr_01": "Learning rate: 5 to 0.1",
    "steps_1520": "Steps: 20,000 to 1,520",
    "seed_0": "Seed: 7 to 0",
    "projection_reseed": "Directions: reseed every step",
    "quadrature_fine": "Frequency grid: fine",
    "signs_uniform": "Rademacher draw: uniform threshold",
    "adam_lr01": "Adam, lr 0.1, 20,000 steps",
    "adam_lr01_short": "Adam, lr 0.1, 1,520 steps",
    "sgd_lr01_short": "SGD, lr 0.1, 1,520 steps",
}
EXTRAS = ("sgd_lr01_short", "sgd_lr01_short_seed0", "adam_lr01_short_seed0")


def scatter(ax, name, metrics, samples):
    xy = samples["after"][:, :2].numpy()
    peak = np.abs(xy).max()
    limit = 4 if peak < 4 else np.ceil(peak)
    ax.scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.4, color="#2563eb", linewidths=0)
    for sign in (-1, 1):
        ax.plot([-limit, limit], [-sign*limit, sign*limit], "--", color="0.8", lw=0.8, zorder=0)
    final = metrics["final"]
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
           xlabel=r"$X_1$", ylabel=r"$X_2$", title=TITLES[name])
    ax.text(0.03, 0.97, f"$\\rho_2$ = {final['correlation_squared_x1_x2']:.3f}\n"
            f"MMD$^2$ = {final['plane_mmd2']:.4f}\n"
            f"radius$^2$/d = {final['mean_squared_radius_over_d']:.2f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent / "results/local/x_ablation")
    args = parser.parse_args()
    metrics, samples, rows = {}, {}, []
    for name in (*CHANGES, *EXTRAS):
        path = args.directory / name
        if not (path / "metrics.json").exists():
            continue
        run = json.loads((path / "metrics.json").read_text())
        data = torch.load(path / "samples.pt", weights_only=True)
        assert all(torch.isfinite(x).all() for x in data.values())
        assert data["after"].shape == (run["config"]["n"], run["config"]["d"])
        metrics[name], samples[name] = run, data
        rows.append(dict(case=name, parent=run["parent"], changes=json.dumps(run["changes"]), **run["final"]))
    with (args.directory / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.directory / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n")
    cases = list(CHANGES)[:9]
    assert all(name in metrics for name in cases)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12), layout="constrained")
    for ax, name in zip(axes.flat, cases):
        scatter(ax, name, metrics[name], samples[name])
    fig.suptitle("One change from baseline per panel | n=1000, D=1024, M=10, 20,000 SGD steps, lr=5, seed=7\n"
                 r"$\rho_2=\mathrm{Corr}(X_1^2,X_2^2)$; smaller MMD$^2$ means a better 2D Gaussian fit",
                 fontsize=12)
    fig.savefig(args.directory / "grid.png", dpi=180)
    plt.close(fig)
    followups = ("sgd_lr01_short", "adam_lr01_short", "adam_lr01")
    if all(name in metrics for name in followups):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
        for ax, name in zip(axes, followups):
            scatter(ax, name, metrics[name], samples[name])
        fig.suptitle("Follow-up: change optimizer, then step count; all other settings fixed", fontsize=12)
        fig.savefig(args.directory / "optimizer_followup.png", dpi=180)
        plt.close(fig)
    for row in rows:
        print(row["case"], "rho2", round(row["correlation_squared_x1_x2"], 4),
              "MMD2", round(row["plane_mmd2"], 5),
              "radius2/d", round(row["mean_squared_radius_over_d"], 3))


if __name__ == "__main__":
    main()
