"""Compare fixed-step and equal-point-exposure minibatch X experiments."""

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


def scatter(ax, xy, title, limit, metrics=None):
    ax.scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.4, color="#2563eb", linewidths=0)
    center = xy.mean(0)
    for sign in (-1, 1):
        xx = np.array([-limit, limit])
        ax.plot(xx, center[1] + sign*(xx-center[0]), "--", color="0.8", lw=0.8, zorder=0)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
           xlabel=r"$X_1$", ylabel=r"$X_2$", title=title)
    if metrics is not None:
        ax.text(0.03, 0.97,
                f"$\\rho_2$ = {metrics['centered_squared_correlation']:.3f}\n"
                f"MMD$^2$ = {metrics['plane_mmd2']:.4f}\n"
                f"radius$^2$/d = {metrics['mean_squared_radius_over_d']:.3f}\n"
                f"updates/point = {metrics['point_updates_mean']:,.0f}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).parent / "results/local/x_batch_size")
    args = parser.parse_args()
    runs = []
    for path in args.directory.glob("b*/metrics.json"):
        metrics = json.loads(path.read_text())
        samples = torch.load(path.parent / "samples.pt", weights_only=True)
        runs.append((metrics["config"]["batch_size"], metrics, samples))
    runs.sort(key=lambda item: item[0])
    assert len(runs) == 7, "Wait for all seven runs to finish."
    initial = runs[0][2]["before"]
    rows = []
    for batch, run, samples in runs:
        assert torch.equal(initial, samples["before"])
        assert all(torch.isfinite(x).all() for x in samples.values())
        assert run["equal_exposure"]["total_point_updates"] == 320000
        assert run["equal_steps"]["total_point_updates"] == batch * 20000
        row = dict(batch_size=batch, equal_exposure_step=run["equal_exposure_step"])
        for stage in ("equal_steps", "equal_exposure"):
            row.update({stage + "_" + k: v for k, v in run[stage].items() if not isinstance(v, list)})
        rows.append(row)
    with (args.directory / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.directory / "summary.json").write_text(json.dumps({str(b): run for b, run, _ in runs}, indent=2)+"\n")
    for stage, key, title in (
        ("equal_steps", "after", "20,000 optimizer steps for every batch size"),
        ("equal_exposure", "after_equal_exposure", "320,000 total point updates; 320 updates per point on average"),
    ):
        peak = max(initial[:, :2].abs().max().item(),
                   *(samples[key][:, :2].abs().max().item() for _, _, samples in runs))
        limit = max(4.5, np.ceil(peak))
        fig, axes = plt.subplots(2, 4, figsize=(16, 9.2), layout="constrained")
        fig.set_constrained_layout_pads(h_pad=0.12, w_pad=0.04, hspace=0.08, wspace=0.03)
        scatter(axes.flat[0], initial[:, :2].numpy(), "Initial shifted X", limit)
        for ax, (batch, run, samples) in zip(list(axes.flat)[1:], runs):
            scatter(ax, samples[key][:, :2].numpy(), f"Batch size {batch}", limit, run[stage])
        fig.suptitle(title + "\nN=1000, D=1024, M=10, SGD lr=5, seed=7; evaluation always uses all 1000 points", fontsize=12)
        fig.savefig(args.directory / (stage + "_grid.png"), dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, label in zip(axes,
            ("centered_squared_correlation", "plane_mmd2", "sliced_ep"),
            (r"$\mathrm{Corr}((X_1-\bar X_1)^2,(X_2-\bar X_2)^2)$", "2D Gaussian MMD squared", "Full-space Epps-Pulley")):
        for stage, legend, color in (("equal_steps", "20,000 steps", "#2563eb"),
                                     ("equal_exposure", "Equal point exposure", "#d97706")):
            ax.plot([b for b, _, _ in runs], [run[stage][metric] for _, run, _ in runs],
                    marker="o", label=legend, color=color)
        ax.set_xscale("log", base=2)
        ax.set_xticks([b for b, _, _ in runs], [str(b) for b, _, _ in runs])
        ax.set(xlabel="Minibatch size", ylabel=label)
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=9)
    fig.savefig(args.directory / "comparison.png", dpi=200)
    plt.close(fig)
    for b, run, _ in runs:
        print(b, {stage: {k: run[stage][k] for k in ("centered_squared_correlation", "plane_mmd2", "sliced_ep")}
                  for stage in ("equal_steps", "equal_exposure")})


if __name__ == "__main__":
    main()
