"""Numerical summaries and a scientific figure for static-training diagnostics."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np


def summarize(path):
    rows = json.loads((path/"students.json").read_text())
    assert len(rows) == 48 and all(r["replay_exact"] for r in rows)
    audits = json.loads((path/"code_audit.json").read_text())
    lookup = {(r["observation"], r["seed"], r["primitives"], r["rule"], r["training_budget"]): r["audit"]
              for r in audits["students"]}
    flat, aggregate = [], {}
    for r in rows:
        for step in (4000, 8000, 12000, 16000):
            milestone = r["milestones"][str(step)]
            out = {key: r[key] for key in ("observation", "seed", "primitives", "rule")}
            out.update(budget=step, selected_step=milestone["selected_step"])
            for split in ("train", "val", "id", "heldout"):
                for metric in ("objective", "reconstruction_mse", "reconstruction_nmse", "single_factor_r2",
                               "all_primitive_factor_r2", "composed_factor_r2", "composed_product_r2",
                               "nonlinear_redundancy_r2", "primitive_consistency"):
                    out[f"{split}_{metric}"] = milestone["scores"][split][metric]
            if step in (4000, 16000):
                audit = lookup[(r["observation"], r["seed"], r["primitives"], r["rule"], step)]
                for split in ("train", "id", "heldout"):
                    for metric in ("decoded_factor_r2", "square_from_linear_r2", "square_from_cross_r2",
                                   "self_squares_surrogate_mse", "self_squares_surrogate_relative_to_teacher_error"):
                        out[f"{split}_{metric}"] = audit[split][metric]
            flat.append(out)
    for kind in ("linear", "nonlinear"):
        for k in (3, 5):
            for rule in ("sums", "cross", "squares", "neural"):
                key = f"{kind}_k{k}_{rule}"
                aggregate[key] = {}
                for step in (4000, 8000, 12000, 16000):
                    matched = [r for r in flat if (r["observation"], r["primitives"], r["rule"], r["budget"]) == (kind, k, rule, step)]
                    assert len(matched) == 3
                    metrics = [metric for metric in matched[0] if metric.startswith(("train_", "val_", "id_", "heldout_"))]
                    aggregate[key][str(step)] = {metric: dict(mean=float(np.mean([r[metric] for r in matched])),
                        sd=float(np.std([r[metric] for r in matched], ddof=1)),
                        seeds=[r[metric] for r in sorted(matched, key=lambda r: r["seed"])]) for metric in metrics}
    counts = {}
    for split, metric in (("heldout", "reconstruction_nmse"), ("heldout", "single_factor_r2"), ("id", "single_factor_r2")):
        bigger_better = metric.endswith("r2")
        deltas = [r["milestones"]["16000"]["scores"][split][metric]-r["milestones"]["4000"]["scores"][split][metric] for r in rows]
        counts[f"{split}_{metric}"] = dict(improved=sum((d > 1e-8 if bigger_better else d < -1e-8) for d in deltas),
                                           unchanged=sum(abs(d) <= 1e-8 for d in deltas),
                                           worsened=sum((d < -1e-8 if bigger_better else d > 1e-8) for d in deltas))
    (path/"aggregate.json").write_text(json.dumps(dict(groups=aggregate, paired_counts=counts), indent=2))
    with (path/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for r in flat for key in r)))
        writer.writeheader(); writer.writerows(flat)
    for key, values in aggregate.items():
        print(key, {metric: [round(values[str(step)][metric]["mean"], 4) for step in (4000, 16000)]
              for metric in ("id_reconstruction_nmse", "heldout_reconstruction_nmse", "heldout_single_factor_r2", "heldout_decoded_factor_r2")})
    print("Paired counts:", counts)
    sources = path/"diagnostic_sources"
    sources.mkdir(exist_ok=True)
    for name in ("diagnose_codes.py", "diagnose_information.py", "summarize_training_diagnosis.py"):
        shutil.copy2(Path(__file__).parent/name, sources/name)
    (sources/"hashes.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources.glob("*.py")}, indent=2))
    plot(rows, aggregate, path)


def plot(rows, aggregate, path):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/compositional-mvp-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(sums="#7b8794", cross="#007f88", squares="#cc8122", neural="#8255a5")
    labels = dict(sums="Sums", cross="Cross-products", squares="Products + squares", neural="Neural rule")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.3))
    for row, kind in enumerate(("linear", "nonlinear")):
        for rule, color in colors.items():
            matched = [r for r in rows if (r["observation"], r["primitives"], r["rule"]) == (kind, 5, rule)]
            x = np.array([h["step"] for h in matched[0]["history"]])/1000
            ys = np.array([[h["validation_objective"] for h in r["history"]] for r in matched])
            for y in ys:
                axes[row, 0].plot(x, y, color=color, alpha=.15, lw=.7)
            axes[row, 0].plot(x, ys.mean(0), color=color, lw=2, label=labels[rule])
            values = aggregate[f"{kind}_k5_{rule}"]
            for col, metric in ((1, "heldout_reconstruction_nmse"), (2, "heldout_single_factor_r2")):
                steps = (4000, 8000, 12000, 16000)
                y = [values[str(step)][metric]["mean"] for step in steps]
                axes[row, col].plot(np.array(steps)/1000, y, "o-", color=color, lw=2)
                for seed in range(3):
                    axes[row, col].plot(np.array(steps)/1000,
                        [values[str(step)][metric]["seeds"][seed] for step in steps], color=color, alpha=.15, lw=.7)
        for col in range(3):
            ax = axes[row, col]
            ax.set_xlabel("Training updates (thousands)")
            ax.grid(alpha=.2)
            ax.set_title(f"{kind.capitalize()} observations")
        axes[row, 0].set_yscale("log")
        axes[row, 0].set_ylabel("ID validation objective (lower is better)")
        axes[row, 0].axvline(12, color="black", linestyle=":", alpha=.4)
        axes[row, 1].set_yscale("log")
        axes[row, 1].set_ylabel("Held-out reconstruction NMSE")
        axes[row, 2].set_ylabel("Held-out separate-variable $R^2$")
        axes[row, 2].axhline(0, color="black", lw=.7, alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Longer training of the same static encoder objective\nFive learned outputs for three physical variables; thin lines show paired seeds", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(path/"training_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(parser.parse_args().path)
