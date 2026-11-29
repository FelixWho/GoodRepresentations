from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=135, bbox_inches="tight")
    plt.close(fig)


def contract(records, out):
    methods = ("vertex", "moments", "parity")
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=True)
    cloud, clouds = plt.subplots(1, 3, figsize=(9, 3), sharex=True, sharey=True)
    bars, hist = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
    seed = min(r["config"]["seed"] for r in records)
    for i, method in enumerate(methods):
        group = [r for r in records if r["config"]["method"] == method and r["config"]["width"] == 4]
        for strength in sorted({r["config"]["strength"] for r in group}):
            trials = [r for r in group if r["config"]["strength"] == strength]
            for j, metric in enumerate(("tv", "alignment")):
                checkpoints = list(zip(*(r["history"] for r in trials)))
                axes[j, i].plot([c[0]["step"] for c in checkpoints],
                                [mean(row[metric] for row in c) for c in checkpoints],
                                marker=".", label=f"weight {strength:g}")
                axes[j, i].set_ylabel(metric)
        axes[0, i].set_title(method)
        axes[1, i].set_xlabel("Training steps")
        axes[0, i].legend(fontsize=8)
        example = next(r for r in group if r["config"]["seed"] == seed and r["config"]["strength"] == 4)
        hist[i].bar(range(16), example["details"]["frequencies"])
        hist[i].axhline(1/16, linestyle=":", color="black")
        hist[i].set_ylabel(method)
        r2 = next(r for r in records if r["config"]["method"] == method and
                  r["config"]["seed"] == seed and r["config"]["width"] == 2)
        x, y = zip(*r2["details"]["points"])
        clouds[i].scatter(x, y, c=r2["details"]["state_ids"], s=5, alpha=0.45, cmap="tab20")
        clouds[i].set_aspect("equal", adjustable="box")
        clouds[i].set_title(method)
    hist[-1].set_xlabel("Predicted vertex ID")
    bars.suptitle(f"Held-out vertex frequencies · seed {seed}, weight 4")
    cloud.suptitle(f"Two-dimensional encoders · seed {seed}, color = input state")
    save(fig, out/"training.png")
    save(bars, out/"occupancy.png")
    save(cloud, out/"embeddings_2d.png")


def matrices(records, out):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    seed = min(r["config"]["seed"] for r in records)
    for ax, (method, weight) in zip(axes, (("parity", 4), ("moments", 4), ("sigreg", .08))):
        r = next(r for r in records if r["config"]["seed"] == seed and
                 r["config"]["method"] == method and r["config"]["strength"] == weight)
        image = ax.imshow(r["details"]["matrix"], vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set(title=method, xlabel="True factor", xticks=range(4), yticks=range(4))
    axes[0].set_ylabel("Embedding coordinate")
    fig.subplots_adjust(right=.85)
    fig.colorbar(image, cax=fig.add_axes([.89, .2, .02, .6]), label="Mean sign product")
    fig.savefig(out/"coordinate_factor.png", dpi=135, bbox_inches="tight")
    plt.close(fig)


def graph_label(row):
    if row["graph"] == "corrupted":
        return f"corrupt {row['corruption']:g}"
    return row["graph"] + (" L2" if row["distance"] == "l2" else "")


def locality(rows, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for i, geometry in enumerate(("easy", "hard")):
        data = [r for r in rows if r["geometry"] == geometry]
        baseline = next(r for r in data if r["graph"] == "none")
        for mu in sorted({r["mu"] for r in data if r["mu"]}):
            g = [r for r in data if r["mu"] == mu]
            corrupt = sorted((r for r in g if r["graph"] in ("oracle","corrupted")), key=lambda r:r["corruption"])
            axes[i,0].plot([r["corruption"] for r in corrupt], [r["coordinate"] for r in corrupt],
                           marker="o", label=f"μ={mu:g}")
            for r in g:
                axes[i,1].scatter(r["precision"], r["coordinate"], marker="x" if mu == 0.1 else "o",
                                  color="tab:blue" if r["graph"] == "knn" else "tab:gray")
            axes[i,2].plot([graph_label(r) for r in g], [r["edge_preserved"] for r in g],
                           marker=".",label=f"μ={mu:g}")
        for j, label in enumerate(("Oracle edge corruption", "Directed edge precision", "Training graph")):
            ax = axes[i,j]
            metric = "coordinate" if j < 2 else "edge_preserved"
            ax.axhline(baseline[metric], color="black", linestyle=":", label="cube only")
            ax.set(xlabel=label, ylabel=geometry+" · "+metric, ylim=(0,1.03))
        axes[i,0].legend(fontsize=8)
        axes[i,2].tick_params(axis="x",labelrotation=45)
    axes[0,1].set_title("Blue = kNN; gray = controls")
    save(fig,out/"locality.png")


def report(records, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    raw, histories, distributions = [], [], []
    keys = ("geometry","method","width","strength","graph","distance","mu","corruption")
    for r in records:
        cfg = r["config"]
        trial = dict(run=r["run"], **cfg)
        raw.append({**trial, "seconds":r["seconds"], **r["metrics"]})
        histories.extend({**trial, **row} for row in r["history"])
        groups[tuple(cfg[k] for k in keys)].append(raw[-1])
        for name in ("frequencies","changed_hist"):
            for i, value in enumerate(r["details"].get(name, [])):
                distributions.append(dict(run=r["run"], distribution=name, index=i, frequency=value))
    summary = []
    for key, trials in groups.items():
        row = dict(zip(keys,key))
        row["seeds"] = len(trials)
        for metric in ("seconds","vertex_error","occupancy","tv","alignment","stability","coordinate",
                       "linear","quadratic","edge_preserved","changed_mean","precision","recall"):
            if metric in trials[0]:
                values = [r[metric] for r in trials]
                row[metric] = mean(values)
                row[metric+"_sd"] = stdev(values) if len(values)>1 else None
        summary.append(row)
    table(out/"per_seed.csv",raw)
    table(out/"summary.csv",summary)
    table(out/"checkpoints.csv",histories)
    table(out/"distributions.csv",distributions)
    lines = ["# Results", "", "Means across training seeds; per-seed results and standard deviations are in the CSV files.", ""]
    if out.name == "exp1_contract":
        contract(records,out)
        for r in summary:
            if r["width"] == 4 and r["strength"] == 4:
                lines.append(f"- {r['method']}: {r['occupancy']:.1f}/16 occupied, TV {r['tv']:.3f}, alignment {r['alignment']:.3f}.")
    elif out.name == "exp2_factorization":
        matrices(records,out)
        for r in summary:
            lines.append(f"- {r['method']} at {r['strength']:g}: coordinate {r['coordinate']:.1%}, linear {r['linear']:.1%}, quadratic {r['quadratic']:.1%}, occupancy {r['occupancy']:.1f}/16, alignment {r['alignment']:.3f}.")
    else:
        locality(summary,out)
        for g in ("easy","hard"):
            b = next(r for r in summary if r["geometry"]==g and r["graph"]=="none")
            for graph in ("knn","oracle","random"):
                r = next(r for r in summary if r["geometry"]==g and r["graph"]==graph and r["mu"]==0.02 and r["distance"]=="l1")
                lines.append(f"- {g} {graph}, μ=0.02: coordinate recovery {r['coordinate']:.1%} versus cube-only {b['coordinate']:.1%}; occupancy {r['occupancy']:.1f} versus {b['occupancy']:.1f}/16, alignment {r['alignment']:.3f} versus {b['alignment']:.3f}, edge precision {r['precision']:.1%}.")
    (out/"results.md").write_text("\n".join(lines)+"\n")
