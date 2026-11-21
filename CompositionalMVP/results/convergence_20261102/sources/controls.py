"""Data-only baselines and an aggregated table for an existing pilot."""
import argparse
import json
from pathlib import Path
import numpy as np


def controls(path):
    all_controls = {}
    for file in sorted(path.glob("*_data.npz")):
        z = np.load(file)
        world = file.name.removesuffix("_data.npz")
        design = np.column_stack([np.ones(len(z["train_x"])), z["train_x"]])
        w = np.linalg.lstsq(design, z["train_y"], rcond=None)[0]
        scores = {}
        for split in ("train", "val", "id", "ood"):
            y = z[f"{split}_y"]
            current = (z[f"{split}_rawx"]-z["target_mean"]) @ z["whiten"]
            direct = np.column_stack([np.ones(len(y)), z[f"{split}_x"]]) @ w
            scores[split] = dict(zero_target_nmse=1.,
                                 persistence_nmse=float(np.mean((current-y)**2)/np.mean(y*y)),
                                 direct_linear_nmse=float(np.mean((direct-y)**2)/np.mean(y*y)))
        all_controls[world] = scores
    (path/"controls.json").write_text(json.dumps(all_controls, indent=2))
    r = json.loads((path/"results.json").read_text())
    lines = ["| World | Method | ID NMSE | OOD NMSE | ID factor alignment | OOD rollout 20 NMSE |",
             "|---|---|---:|---:|---:|---:|"]
    for world in dict.fromkeys(v["world"] for v in r["runs"]):
        methods = dict.fromkeys(v["method"] for v in r["runs"] if v["world"] == world)
        for method in methods:
            runs = [v for v in r["runs"] if v["world"] == world and v["method"] == method]
            values = [[v["scores"]["id"]["nmse"], v["scores"]["ood"]["nmse"],
                       v["scores"]["id"]["future_factor_alignment_r2"],
                       v["rollouts"]["ood"]["sensor_nmse"][-1]] for v in runs]
            a = np.array(values)
            desc = [f"{m:.4f} ± {s:.4f}" for m, s in zip(a.mean(0), a.std(0, ddof=1))]
            lines.append(f"| {world} | {method} | " + " | ".join(desc) + " |")
        for method in ("persistence", "direct_linear"):
            c = all_controls[world]
            lines.append(f"| {world} | {method} (no bottleneck) | {c['id'][method+'_nmse']:.4f} | {c['ood'][method+'_nmse']:.4f} | — | — |")
    text = "\n".join(lines) + "\n"
    (path/"table.md").write_text(text)
    print(text)
    print("Capacity oracles (future factors supplied, not prediction baselines):")
    print(json.dumps(r["capacity_oracles"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    controls(p.parse_args().path)
