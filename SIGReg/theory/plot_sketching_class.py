"""Illustrate Gaussian random projections of smooth non-Gaussian product data."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    rng = np.random.default_rng(7)
    d, n, block = 1024, 40_000, 1000
    sigma, r = 0.25, 15 / 16
    a = rng.normal(size=d)
    a /= np.linalg.norm(a)
    projections, fourth, gaussian_fourth = [], [], []
    for start in range(0, n, block):
        size = min(block, n - start)
        x = (np.sqrt(r) * (2 * rng.integers(2, size=(size, d)) - 1)
             + sigma * rng.normal(size=(size, d)))
        projections.append(x @ a)
        fourth.append(np.mean(x**4, axis=1))
        gaussian_fourth.append(np.mean(rng.normal(size=(size, d))**4, axis=1))
    projections = np.concatenate(projections)
    fourth = np.concatenate(fourth)
    gaussian_fourth = np.concatenate(gaussian_fourth)
    np.testing.assert_allclose(projections.var(), 1, atol=0.025)
    np.testing.assert_allclose(fourth.mean(), 3 - 2 * r**2, atol=0.003)
    np.testing.assert_allclose(gaussian_fourth.mean(), 3, atol=0.012)

    blue, dark = "#1978a5", "#343c45"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.35))
    grid = np.linspace(-3.8, 3.8, 600)
    normal = lambda z: np.exp(-z*z / 2) / np.sqrt(2 * np.pi)
    density = (normal((grid - np.sqrt(r)) / sigma)
               + normal((grid + np.sqrt(r)) / sigma)) / (2 * sigma)
    axes[0].plot(grid, density, color=blue, lw=2, label="Noisy coin flips")
    axes[0].plot(grid, normal(grid), color=dark, ls="--", lw=1.5,
                 label="Gaussian data")
    axes[0].set(title="Every coordinate is non-Gaussian", xlabel=r"$X_1$",
                ylabel="Density", xlim=(-3, 3))

    axes[1].hist(projections, bins=np.linspace(-3.8, 3.8, 65), density=True,
                 color=blue, alpha=0.45, edgecolor="none")
    axes[1].plot(grid, normal(grid), color=dark, ls="--", lw=1.5)
    axes[1].set(title=r"Random projection: $d=1024$", xlabel=r"$a^\top X$",
                xlim=(-3.8, 3.8))

    bins = np.linspace(1, 4.8, 130)
    axes[2].hist(fourth, bins=bins, density=True, color=blue, alpha=0.7,
                 edgecolor="none")
    axes[2].hist(gaussian_fourth, bins=bins, density=True, histtype="step",
                 color=dark, ls="--", lw=1.5)
    axes[2].set(title="The full vector separates them", xlabel=r"$d^{-1}\sum_i X_i^4$",
                xlim=(1, 4.4))
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.tight_layout(w_pad=1.6, rect=(0, 0.16, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=2, frameon=False, fontsize=8)
    output = Path(__file__).resolve().parents[2] / "output/pdf/gaussian_projections.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
