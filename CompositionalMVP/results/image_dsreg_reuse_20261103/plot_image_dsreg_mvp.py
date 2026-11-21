"""Reproduce summary.png/PDF from frozen image-MVP grading JSON files.

Run with the repository's existing Python environment, for example:
    .venv/bin/python CompositionalMVP/results/image_dsreg_reuse_20261103/plot_image_dsreg_mvp.py

The script only reads results and writes figure artifacts. It neither imports
nor modifies the learner, and never uses grading labels for model selection.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/image-dsreg-matplotlib")
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


SEEDS = (0, 1, 2)
MARKERS = ("o", "s", "^")
DSREG = "#246da0"
UNROTATED = "#c57830"
CONTROL = "#72777e"
ORACLE = "#816295"
THRESHOLD = 0.05


def read_json(path):
    return json.loads(path.read_text())


def seed_category_means(records, basis, category, metric="reuse"):
    values = []
    for seed in SEEDS:
        selected = [
            row for row in records
            if row["seed"] == seed and row["basis"] == basis
            and row["support_size"] == 128
            and row["grading_only_kind"] == category
        ]
        if not selected:
            raise ValueError(f"Missing seed={seed}, basis={basis}, category={category}")
        values.append(float(np.mean([row[metric]["normalized_mse"] for row in selected])))
    return values


def load_plot_data(directory):
    perception = read_json(directory / "perception_grading.json")
    reuse = read_json(directory / "reuse_grading.json")
    records = reuse["annotated_target_records"]
    if sorted(row["seed"] for row in perception["seeds"]) != list(SEEDS):
        raise ValueError("Expected exactly seeds 0, 1, and 2.")
    factors = {
        basis: [
            row["bases"][basis]["splits"]["test"]["matched_affine"]["per_factor_r2"]
            for row in sorted(perception["seeds"], key=lambda row: row["seed"])
        ]
        for basis in ("unrotated", "dsreg")
    }
    product = {
        "DSReg reuse": seed_category_means(records, "dsreg", "product_product"),
        "Unrotated reuse": seed_category_means(records, "unrotated", "product_product"),
        "One call": seed_category_means(records, "dsreg", "product_product", "one_call_frozen"),
        "Remove product": seed_category_means(records, "dsreg", "product_product", "remove_product_like"),
        "Scratch": seed_category_means(records, "dsreg", "product_product", "scratch"),
    }
    diagnostic = []
    for seed in SEEDS:
        oracle = read_json(directory / f"oracle_factor_reuse_seed{seed}.json")
        if not oracle["factors_supplied"] or oracle["image_encoder_used"]:
            raise ValueError("Expected the explicitly supplied-factor diagnostic.")
        kinds = {row["task"]: row["grading_only_kind"] for row in records if row["seed"] == seed}
        tasks = [row for row in oracle["test"]["128"]["tasks"] if kinds[row["task"]] == "product_product"]
        diagnostic.append(float(np.mean([row["reuse"]["normalized_mse"] for row in tasks])))
    product["Supplied-factor diagnostic"] = diagnostic
    other = {
        category: {basis: seed_category_means(records, basis, category) for basis in ("dsreg", "unrotated")}
        for category in ("sum_sum", "sum_product", "product_sum")
    }
    return {"seeds": list(SEEDS), "test_factor_r2": factors, "product_nmse": product, "other_nmse": other}


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dedede", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def draw_seed_points(ax, x, values, color, offset=0.055):
    for seed, marker in zip(SEEDS, MARKERS):
        ax.scatter(x + (seed - 1) * offset, values[seed], marker=marker,
                   s=43, color=color, edgecolors="white", linewidths=0.65, zorder=4)
    mean = float(np.mean(values))
    ax.plot([x - 0.15, x + 0.15], [mean, mean], color=color, linewidth=2.2, zorder=5)
    return mean


def make_figure(data, directory):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(16.1, 5.8),
                             gridspec_kw={"width_ratios": [1.0, 1.9, 1.4]})
    fig.subplots_adjust(left=0.052, right=0.99, bottom=0.27, top=0.76, wspace=0.31)
    fig.suptitle("Image MVP: factor recovery and frozen mechanism reuse",
                 x=0.052, y=0.98, ha="left", fontsize=16)
    fig.text(0.052, 0.925, "All three independent seeds; held-out query outcomes. Target support size = 128.",
             fontsize=10, color="#454545")
    seed_handles = [Line2D([], [], color=CONTROL, marker=marker, linestyle="None", label=f"Seed {seed}", markersize=6)
                    for seed, marker in zip(SEEDS, MARKERS)]
    fig.legend(handles=seed_handles, loc="upper right", bbox_to_anchor=(0.99, 0.922),
               ncol=3, frameon=False, fontsize=9, handletextpad=0.35, columnspacing=1.2)

    # A: each small point is one held-out factor score; large markers are seed means.
    ax = axes[0]
    ax.set_title("A  Coordinate recovery\nTest $R^2$, matched one-coordinate affine probes", loc="left", fontsize=11, pad=13)
    arrays = [np.asarray(data["test_factor_r2"][basis]) for basis in ("unrotated", "dsreg")]
    for seed, marker in zip(SEEDS, MARKERS):
        means = [float(a[seed].mean()) for a in arrays]
        ax.plot([0, 1], means, color="#b7b7b7", linewidth=0.8, zorder=1)
        for group, (values, color) in enumerate(zip(arrays, (UNROTATED, DSREG))):
            positions = group + (seed - 1) * 0.07 + np.linspace(-0.022, 0.022, len(values[seed]))
            ax.scatter(positions, values[seed], marker=marker, s=20, color=color, alpha=0.45, zorder=2)
            ax.scatter(group, means[group], marker=marker, s=45, color=color,
                       edgecolors="white", linewidths=0.65, zorder=4)
    for group, values in enumerate(arrays):
        ax.text(group, 1.035, f"Mean {values.mean():.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks([0, 1], ["Unrotated\nfrozen codes", "After DSReg\nrotation"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Test factor $R^2$ (higher is better)")
    style_axes(ax)

    # B: two three-variable-product tasks averaged within each seed.
    ax = axes[1]
    ax.set_title("B  Novel three-variable product\nTwo tasks per seed; mean query NMSE", loc="left", fontsize=11, pad=13)
    keys = list(data["product_nmse"])
    colors = [DSREG, UNROTATED, CONTROL, CONTROL, CONTROL, ORACLE]
    labels = ["DSReg\nreuse", "Unrotated\nreuse", "One\ncall", "Remove\nproduct", "Scratch\nDSReg codes", "Supplied-factor\ndiagnostic"]
    ax.axvspan(4.55, 5.45, color=ORACLE, alpha=0.07, zorder=0)
    ax.axvline(4.5, color="#c0b4c9", linewidth=0.8, linestyle="--")
    for x, (key, color) in enumerate(zip(keys, colors)):
        values = data["product_nmse"][key]
        mean = draw_seed_points(ax, x, values, color)
        label = f"{mean:.3f}" if mean >= 0.001 else f"{mean:.1e}"
        ax.text(x, max(values) * 1.35, label, ha="center", va="bottom", fontsize=9, color=color)
    ax.set_yscale("log")
    ax.set_ylim(0.00009, 3.0)
    ax.set_yticks([0.0001, 0.001, 0.01, 0.05, 0.1, 1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
    ax.axhline(THRESHOLD, color="#ae4b49", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(5.43, THRESHOLD * 1.11, "5% target", ha="right", va="bottom", color="#ae4b49", fontsize=9)
    ax.set_xticks(range(len(keys)), labels)
    ax.set_xlim(-0.45, 5.45)
    ax.set_ylabel("Query NMSE (log scale; lower is better)")
    style_axes(ax)

    # C: paired seed results by program category; these are not all novel operator compositions.
    ax = axes[2]
    ax.set_title("C  Other target programs\nFrozen reuse; mean query NMSE", loc="left", fontsize=11, pad=13)
    categories = list(data["other_nmse"])
    for x, category in enumerate(categories):
        for basis, shift, color in (("dsreg", -0.15, DSREG), ("unrotated", 0.15, UNROTATED)):
            draw_seed_points(ax, x + shift, data["other_nmse"][category][basis], color, offset=0.04)
    ax.axhline(THRESHOLD, color="#ae4b49", linestyle="--", linewidth=1.1)
    ax.text(2.4, THRESHOLD + 0.015, "5% target", ha="right", color="#ae4b49", fontsize=9)
    ax.set_xticks(range(3), ["Repeated\nsum", "Sum/product\nnew binding", "Product/sum\nnew binding"])
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Query NMSE (lower is better)")
    ax.legend(handles=[Line2D([], [], color=DSREG, linewidth=2, label="DSReg"),
                       Line2D([], [], color=UNROTATED, linewidth=2, label="Unrotated")],
              loc="upper left", frameon=False, fontsize=9)
    style_axes(ax)

    fig.text(0.052, 0.14, "Points identify seeds; thick horizontal ticks are arithmetic means. Panel A also shows each factor's score as a small point.",
             fontsize=9, color="#454545")
    fig.text(0.052, 0.095, "B: one-call restriction, product removal and scratch use DSReg codes. Supplied-factor diagnostic receives true factors and bypasses the image encoder.",
             fontsize=9, color="#454545")
    fig.text(0.052, 0.05, "Repeated sum is linear; mixed targets test new argument bindings. DSReg product NMSE = 0.163, so the 5% accuracy target is not met.",
             fontsize=9, color="#454545")
    fig.savefig(directory / "summary.png", dpi=200, facecolor="white")
    fig.savefig(directory / "summary.pdf", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    directory = args.results_dir.resolve()
    data = load_plot_data(directory)
    sources = ["perception_grading.json", "reuse_grading.json"] + [f"oracle_factor_reuse_seed{seed}.json" for seed in SEEDS]
    data["source_sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in sources}
    data["aggregation"] = "Reuse points are arithmetic means over tasks within each seed; mean ticks average the three seed means. NMSE is MSE / query outcome variance."
    (directory / "summary_plot_data.json").write_text(json.dumps(data, indent=2) + "\n")
    make_figure(data, directory)
    print(directory / "summary.png")
    print(directory / "summary.pdf")


if __name__ == "__main__":
    main()
