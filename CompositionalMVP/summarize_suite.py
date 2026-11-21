"""Summarize saved world-suite fits; no fitting or model selection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from worlds import WORLDS


def summarize(path):
    rows = json.loads((path/"results.json").read_text())
    controls = json.loads((path/"controls.json").read_text())
    config = json.loads((path/"config.json").read_text())
    expected = len(config["worlds"])*len(config["sensors"])*len(config["methods"])*len(config["seeds"])
    if len(rows) != expected:
        raise ValueError(f"Incomplete campaign: {len(rows)}/{expected} fits")
    methods, worlds, sensors = config["methods"], config["worlds"], config["sensors"]
    table = ["# Seven-world suite: numerical results", "",
             "Mean ± sample standard deviation across paired data/sensor/training seeds. Recovery R² uses a training-fitted one-coordinate readout for each true future variable. Higher is better; negative is possible. Prediction NMSE is lower-is-better. No test-time rematching.", ""]
    aggregate, flat = {}, []
    for sensor in sensors:
        table += [f"## {sensor} measurements", "",
                  "| World | Model | ID recovery R² | Unseen-combination recovery R² | Unseen-combination prediction NMSE | 20-step prediction NMSE |",
                  "|---|---|---:|---:|---:|---:|"]
        for world in worlds:
            for method in methods:
                rs = [r for r in rows if r["world"] == world and r["sensor"] == sensor and r["method"] == method]
                a = np.array([[r["scores"]["id"]["factor_r2"], r["scores"]["ood"]["factor_r2"],
                               r["scores"]["ood"]["nmse"], r["rollouts"]["ood"]["sensor_nmse"][-1]] for r in rs])
                key = f"{world}_{sensor}_{method}"
                aggregate[key] = dict(mean=a.mean(0).tolist(), sd=a.std(0, ddof=1).tolist(),
                                      metric_order=["id_recovery", "ood_recovery", "ood_prediction", "ood_rollout20"])
                cells = [f"{m:.3f} ± {s:.3f}" for m, s in zip(a.mean(0), a.std(0, ddof=1))]
                table.append(f"| {WORLDS[world].title} | {method} | "+" | ".join(cells)+" |")
                for r in rs:
                    flat.append(dict(world=world, sensor=sensor, seed=r["seed"], method=method,
                                     parameters=r["parameters"], id_recovery=r["scores"]["id"]["factor_r2"],
                                     ood_recovery=r["scores"]["ood"]["factor_r2"], ood_nmse=r["scores"]["ood"]["nmse"],
                                     rollout20_nmse=r["rollouts"]["ood"]["sensor_nmse"][-1]))
            base = [controls[f"{world}_{sensor}_{seed}"]["ood"] for seed in config["seeds"]]
            for key in ("persistence_nmse", "direct_linear_nmse"):
                vals = [r[key] for r in base]
                table.append(f"| {WORLDS[world].title} | {key.removesuffix('_nmse')} (full sensor) | — | — | {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f} | — |")
        table.append("")
    (path/"TABLE.md").write_text("\n".join(table)+"\n")
    (path/"aggregate.json").write_text(json.dumps(aggregate, indent=2))
    with (path/"metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    print(f"Completed {len(rows)} fits; {sum(r['elapsed_seconds'] for r in rows):.1f} seconds recorded fit time")
    for sensor in sensors:
        print("\n", sensor)
        for world in worlds:
            vals = [aggregate[f"{world}_{sensor}_{method}"]["mean"] for method in methods]
            print(world, "recovery", [round(v[0], 3) for v in vals],
                  "OOD prediction", [round(v[2], 3) for v in vals])
    plot(rows, config, path)


def plot(rows, config, path):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/compositional-mvp-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    worlds, sensors, methods = config["worlds"], config["sensors"], config["methods"]
    labels = {"cross": "Different-variable products", "quadratic": "Products and squares", "mlp": "Neural decoder"}
    sensor_labels = {"cross": "Favorable measurements", "fourier": "General nonlinear measurements"}
    colors = {"cross": "#197b8a", "quadratic": "#ce8632", "mlp": "#875da0"}
    fig, axes = plt.subplots(2, len(sensors), figsize=(7.8*len(sensors), 9.5), squeeze=False)
    for col, sensor in enumerate(sensors):
        for j, method in enumerate(methods):
            values = [[r for r in rows if r["world"] == world and r["sensor"] == sensor and r["method"] == method]
                      for world in worlds]
            for row in range(2):
                ax = axes[row, col]
                vals = [[r["scores"]["id"]["factor_r2"] if row == 0 else r["scores"]["ood"]["nmse"]
                         for r in rs] for rs in values]
                x = np.arange(len(worlds))+(j-1)*.20
                ax.plot(x, [np.mean(v) for v in vals], "o", color=colors[method],
                        label=labels[method], markersize=7, zorder=4)
                for xx, v in zip(x, vals):
                    ax.scatter(np.full(len(v), xx), v, color=colors[method], alpha=.35, s=15)
                ax.set_xticks(range(len(worlds)), [WORLDS[w].title.replace(" ", "\n", 1) for w in worlds], fontsize=9)
                ax.grid(axis="y", alpha=.2)
                if row == 0:
                    ax.axhline(0, color="gray", lw=.8)
                    ax.set_title(sensor_labels[sensor], fontsize=13)
                    ax.set_ylabel("Recovery of hidden quantities (R²; higher is better)")
                    ax.set_ylim(min(-.1, ax.get_ylim()[0]), 1.06)
                else:
                    ax.set_yscale("log")
                    ax.set_ylabel("Error on unseen combinations (lower is better)")
        axes[0, col].legend(fontsize=9, loc="lower left")
    fig.suptitle("A broad pilot: does restricting operations help across different worlds?\nLarge dots: three-run means. Small dots: independent sensor/data/training seeds.", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(path/"comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    summarize(p.parse_args().path)
