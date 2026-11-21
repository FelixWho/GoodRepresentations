"""Summarize the same-snapshot encoder experiment without selecting seeds."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np


def summarize(path):
    cfg = json.loads((path/"config.json").read_text())
    teachers = json.loads((path/"teachers.json").read_text())
    rows = json.loads((path/"students.json").read_text())
    expected = len(cfg["observations"])*len(cfg["seeds"])*len(cfg["budgets"])*4
    if len(rows) != expected:
        raise ValueError(f"Incomplete: {len(rows)}/{expected}")
    table = ["# Static encoder experiment: numerical results", "",
             "All targets describe another augmented view of the SAME snapshot. No temporal prediction. Means ± sample SD over paired seeds; assignments/probe coefficients fitted on training data only.", "",
             "## Frozen teachers", "",
             "| Observation | Seed | ID linear factor R² | ID nonlinear factor R² | Held-out nonlinear factor R² | View disagreement |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, t in teachers.items():
        q = t["quality"]
        table.append(f"| {key.rsplit('_',1)[0]} | {key.rsplit('_',1)[1]} | {q['id']['linear_factor_r2']:.3f} | {q['id']['nonlinear_factor_r2']:.3f} | {q['heldout']['nonlinear_factor_r2']:.3f} | {q['id']['whitened_view_mse']:.4f} |")
    aggregate, flat = {}, []
    for kind in cfg["observations"]:
        for k in cfg["budgets"]:
            table += ["", f"## {kind} observations, {k} primitives", "",
                      "| Reconstruction rule | ID reconstruction NMSE ↓ | ID single-factor R² ↑ | Held-out single-factor R² ↑ | Held-out composed-factor R² ↑ | Held-out product R² ↑ | ID redundancy R² |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for rule in cfg["rules"]:
                rs = [r for r in rows if r["observation"] == kind and r["primitives"] == k and r["rule"] == rule]
                values = []
                for r in rs:
                    i, h = r["scores"]["id"], r["scores"]["heldout"]
                    v = [i["reconstruction_nmse"], i["single_factor_r2"], h["single_factor_r2"],
                         h["composed_factor_r2"], h["composed_product_r2"], i["nonlinear_redundancy_r2"]]
                    values.append(v)
                    flat.append(dict(observation=kind, primitives=k, rule=rule, seed=r["seed"],
                                     parameters=r["parameters"], id_reconstruction=v[0], id_recovery=v[1],
                                     heldout_recovery=v[2], heldout_composed_recovery=v[3], heldout_product=v[4], redundancy=v[5]))
                a = np.array(values)
                avg, sd = a.mean(0), a.std(0, ddof=1)
                aggregate[f"{kind}_k{k}_{rule}"] = dict(mean=avg.tolist(), sd=sd.tolist(),
                    metric_order=["id_reconstruction", "id_recovery", "heldout_recovery", "heldout_composed_recovery", "heldout_product", "redundancy"])
                cells = [f"{v:.3f} ± {s:.3f}" for v,s in zip(avg,sd)]
                table.append(f"| {rule} | "+" | ".join(cells)+" |")
    (path/"TABLE.md").write_text("\n".join(table)+"\n")
    (path/"aggregate.json").write_text(json.dumps(aggregate, indent=2))
    with (path/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    print(f"{len(teachers)} teachers; {len(rows)} students")
    for key,value in aggregate.items():
        print(key, [round(v,3) for v in value["mean"]])
    print("Metric order: ID reconstruction, ID recovery, held-out recovery, held-out composed recovery, held-out product, redundancy")
    plot(rows, cfg, path)


def plot(rows, cfg, path):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/compositional-mvp-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"sums":"Sums only", "cross":"Products between quantities", "squares":"Products and squares", "neural":"Neural reconstruction"}
    colors = {"sums":"#86939e", "cross":"#197b8a", "squares":"#ce8632", "neural":"#875da0"}
    fig, axes = plt.subplots(2, len(cfg["budgets"]), figsize=(7*len(cfg["budgets"]), 9), squeeze=False)
    for row, kind in enumerate(cfg["observations"]):
        for col, k in enumerate(cfg["budgets"]):
            ax=axes[row,col]
            for rule in cfg["rules"]:
                rs=[r for r in rows if r["observation"]==kind and r["primitives"]==k and r["rule"]==rule]
                x=[r["scores"]["id"]["reconstruction_nmse"] for r in rs]
                y=[r["scores"]["id"]["single_factor_r2"] for r in rs]
                ax.scatter(x,y,color=colors[rule],alpha=.45,s=30)
                ax.scatter(np.mean(x),np.mean(y),color=colors[rule],s=100,label=labels[rule],edgecolor="white")
            ax.set_title(f"{kind.capitalize()} observations; {k} learned quantities")
            ax.set_xlabel("Teacher reconstruction error (lower is better)")
            ax.set_ylabel("Recovery of current quantities (R²; higher is better)")
            ax.grid(alpha=.2)
            ax.legend(fontsize=9)
    fig.suptitle("Original encoder objective: reconstruction and recovered variables\nSmall dots: paired seeds. Large dots: means. No future targets.",fontsize=14)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(path/"comparison.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    summarize(p.parse_args().path)
