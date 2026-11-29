"""Replot a fixed-step Experiment 1 report from its saved validation_grid.csv."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


METRICS = {"sw2_b8": "Sliced Wasserstein-2", "mmd2_1_b8": "Gaussian-kernel MMD²",
           "heldout_alignment": "Held-out alignment loss"}


def checkpoint_plots(folder):
    groups = defaultdict(list)
    with (folder / "validation_grid.csv").open() as source:
        for row in csv.DictReader(source):
            if row["dataset"] != "laplace" or row["budget"] != "steps":
                raise ValueError("expected a fixed-step Laplace report")
            key = int(row["dim"]), float(row["weight"]), int(row["step"]), row["method"]
            groups[key].append(row)

    pairs = []
    for dim in sorted({key[0] for key in groups}):
        weights = sorted({w for d, w, _, _ in groups if d == dim})
        for axis, xlabel in (("step", "Training steps"), ("train_seconds", "Training seconds")):
            fig, axes = plt.subplots(len(METRICS), len(weights), squeeze=False,
                                     figsize=(4 * len(weights), 7.5), sharex="col",
                                     sharey="row", layout="constrained")
            for column, weight in enumerate(weights):
                steps = sorted({s for d, w, s, _ in groups if (d, w) == (dim, weight)})
                for method, label in (("full", "Full SIGReg"), ("block", "Blockwise SIGReg")):
                    checkpoints = [groups[dim, weight, s, method] for s in steps]
                    xs = [mean(float(r[axis]) for r in rows) for rows in checkpoints]
                    for index, (metric, ylabel) in enumerate(METRICS.items()):
                        ys = [mean(float(r[metric]) for r in rows) for rows in checkpoints]
                        ax = axes[index, column]
                        ax.plot(xs, ys, marker="o", label=label)
                        if column == 0:
                            ax.set_ylabel(ylabel)
                axes[0, column].set_title(f"Weight {weight:g}")
                axes[-1, column].set_xlabel(xlabel)
            axes[0, 0].legend(fontsize="small")
            fig.suptitle(f"Embedding width {dim} · mean across seeds")
            fig.savefig(folder / f"checkpoints_{axis}_d{dim}.png", dpi=140)
            plt.close(fig)

        for weight in weights:
            for step in sorted({s for d, w, s, _ in groups if (d, w) == (dim, weight)}):
                full = {r["seed"]: r for r in groups[dim, weight, step, "full"]}
                block = {r["seed"]: r for r in groups[dim, weight, step, "block"]}
                if full.keys() != block.keys():
                    raise ValueError("full and blockwise checkpoints require paired seeds")
                for seed, a in full.items():
                    b = block[seed]
                    record = dict(dim=dim, weight=weight, step=step, seed=seed)
                    for key in ("train_seconds", *METRICS):
                        record["full_" + key] = float(a[key])
                        record["block_" + key] = float(b[key])
                    low, high = sorted((float(a["heldout_alignment"]), float(b["heldout_alignment"])))
                    record["alignment_within_5pct"] = high <= 1.05 * low
                    pairs.append(record)

    with (folder / "paired_checkpoints.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_folder", type=Path)
    checkpoint_plots(parser.parse_args().report_folder)
