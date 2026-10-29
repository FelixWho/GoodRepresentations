"""Summarize every completed campaign run, with paired-seed comparisons."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"sigreg-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


COLORS = {"random": "#147d92", "spectral": "#c26031"}


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values)>1 else 0.
    radius = float(t.ppf(.975, len(values)-1)*sd/np.sqrt(len(values))) if len(values)>1 else None
    return dict(n=len(values), mean=mean, sd=sd, minimum=float(values.min()),
                maximum=float(values.max()), ci95=None if radius is None else [mean-radius, mean+radius])


def summarize(directory):
    plan = json.loads((directory/"plan.json").read_text())
    runs, missing = [], []
    for job in plan["plan"]:
        filename = directory/(job["id"]+".json")
        if filename.exists():
            run = json.loads(filename.read_text())
            if run["job"] != job or run["source_hashes"] != plan["source_hashes"]:
                raise RuntimeError(f"Provenance mismatch: {filename}")
            eigenvalues = np.array(run["final"]["eigenvalues"])
            run["final"]["tail_trace_fraction"] = float(eigenvalues[job["model"]["r"]:].sum()/eigenvalues.sum())
            runs.append(run)
        else:
            missing.append(job["id"])
    metrics = ["variance_good", "variance_bad", "weak_to_good_ratio", "weak_trace_fraction",
               "effective_rank", "tail_trace_fraction", "random_objective", "spectral_objective", "random_objective_se"]
    report = dict(planned=len(plan["plan"]), completed=len(runs), missing=missing,
                  total_training_seconds=sum(run["seconds"] for run in runs), groups={})
    for group in dict.fromkeys(job["group"] for job in plan["plan"]):
        selected = [run for run in runs if run["job"]["group"] == group]
        if not selected:
            continue
        result = dict(purpose=selected[0]["job"]["purpose"], model=selected[0]["model"],
                      options=selected[0]["job"]["options"], certificate=selected[0]["certificate"],
                      methods={})
        for method in ["random", "spectral"]:
            sample = [run for run in selected if run["method"] == method]
            if sample:
                result["methods"][method] = {metric: interval([run["final"][metric] for run in sample])
                                               for metric in metrics}
                result["methods"][method]["ranks"] = {
                    str(tolerance): interval([run["final"]["relative_eigenvalue_ranks"][str(tolerance)] for run in sample])
                    for tolerance in [1e-2, 1e-3, 1e-4, 1e-6]}
        by_id = {(run["method"], run["seed"]): run for run in selected}
        seeds = sorted({run["seed"] for run in selected
                        if ("random", run["seed"]) in by_id and ("spectral", run["seed"]) in by_id})
        if seeds:
            jr, je, patterns = [], [], []
            for seed in seeds:
                random = by_id["random", seed]["final"]
                spectral = by_id["spectral", seed]["final"]
                jr.append(random["random_objective"]-spectral["random_objective"])
                je.append(random["spectral_objective"]-spectral["spectral_objective"])
                patterns.append(random["weak_to_good_ratio"] < .05
                                and spectral["weak_to_good_ratio"] > .25 and jr[-1] < 0 and je[-1] > 0)
            result["paired"] = dict(seeds=seeds, random_objective_random_minus_spectral=interval(jr),
                                    spectral_objective_random_minus_spectral=interval(je),
                                    selective_suppression_pattern_count=sum(patterns),
                                    selective_suppression_pattern_definition=
                                    "random Vb/Vg < .05, spectral Vb/Vg > .25, and each prefers its own objective")
        report["groups"][group] = result
    (directory/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    rows = []
    for run in runs:
        rows.append(dict(id=run["job"]["id"], group=run["job"]["group"], method=run["method"],
                         seed=run["seed"], d=run["model"]["d"], n=run["model"]["n"],
                         **{metric: run["final"][metric] for metric in metrics}))
    if rows:
        with (directory/"runs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return report, runs


def save(fig, directory, name):
    for suffix in ["png", "pdf"]:
        fig.savefig(directory/f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def plot_replication(directory, runs):
    anchor = [run for run in runs if run["job"]["group"] == "anchor"]
    if not anchor:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), layout="constrained")
    for method_index, method in enumerate(["random", "spectral"]):
        group = [run for run in anchor if run["method"] == method]
        if not group:
            continue
        color = COLORS[method]
        for factor_index, key in enumerate(["variance_good", "variance_bad"]):
            position = method_index*3+factor_index
            values = [run["final"][key] for run in group]
            axes[0].scatter(position+np.linspace(-.13,.13,len(values)), values, color=color, alpha=.8, s=25)
            axes[0].plot([position-.24,position+.24], [np.mean(values)]*2, color=color, linewidth=2)
        spectra = np.array([run["final"]["eigenvalues"] for run in group])
        x = np.arange(1, spectra.shape[1]+1)
        axes[1].semilogy(x, np.median(spectra, axis=0), label=method, color=color)
        axes[1].fill_between(x, spectra.min(0), spectra.max(0), color=color, alpha=.2)
        for objective_index, key in enumerate(["random_objective", "spectral_objective"]):
            values = [run["final"][key] for run in group]
            x = objective_index+(method_index-.5)*.35
            axes[2].bar(x, np.mean(values), width=.33, color=color,
                        label=method if objective_index==0 else None, alpha=.8)
            axes[2].scatter(x+np.linspace(-.1,.1,len(values)), values, color="black", s=8)
    axes[0].set_xticks([0,1,3,4], ["Random\nstronger", "Random\nweaker", "Spectral\nstronger", "Spectral\nweaker"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Per-factor variance (squared representation units; log scale)")
    axes[0].set_title("Retained variance: seed dots and mean lines")
    axes[1].set_xlabel("Covariance eigenvalue index (largest first)")
    axes[1].set_ylabel("Eigenvalue (squared representation units; log scale)")
    axes[1].set_title("Population spectra: median and seed range")
    axes[1].legend()
    axes[2].set_xticks([0,1], ["Random-slice objective", "Spectral objective"])
    axes[2].set_ylabel(r"$J=\mathrm{MSE}_{\rm views}/4+\beta R$ (lower is better)")
    axes[2].set_title("Full loss: seed-mean bars and seed dots")
    axes[2].legend(title="Training method")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Unrestricted empirical training | d=128, N=32 | 12,000 steps per run", fontsize=14)
    fig.supxlabel("Variance 1: orthogonal-encoder baseline; near 0: suppression. "
                  "Spectrum shading: full seed range.\n"
                  "J uses custom objective units, not plain MSE/MAE; β = λ / (1 − λ); "
                  "R = batch-scaled Epps–Pulley statistic. Lower J need not mean better retention.", fontsize=10)
    save(fig, directory, "replication")


def plot_robustness(directory, report):
    names = ["dimension_32", "dimension_64", "anchor", "dimension_256", "dimension_512",
             "ratio_d64", "ratio_d256", "certified_n8", "rotated_input", "gaussian_init",
             "spectral_warm_start", "sgd", "slices_16", "slices_256", "slices_1024", "long_training",
             "batch_exceeds_dimension", "dimension_512_refined"]
    groups = [(name, report["groups"][name]) for name in names if name in report["groups"]]
    if not groups:
        return
    fig, axis = plt.subplots(figsize=(10, .4*len(groups)+1.8), layout="constrained")
    for y, (name, group) in enumerate(groups):
        for method, metrics in group["methods"].items():
            value = metrics["weak_to_good_ratio"]
            axis.errorbar(value["mean"], y+(-.1 if method=="random" else .1),
                          xerr=[[value["mean"]-value["minimum"]], [value["maximum"]-value["mean"]]],
                          fmt="o", color=COLORS[method], capsize=3,
                          label=method if y==0 else None)
    axis.set_yticks(range(len(groups)), [name.replace("_", " ") for name, _ in groups])
    axis.invert_yaxis()
    axis.set_xscale("log")
    axis.set_xlabel(r"$V_b/V_g$: weaker / stronger per-factor variance (dimensionless; log scale)")
    axis.set_title("Robustness checks | dots: seed means; whiskers: full seed range")
    axis.grid(axis="x", alpha=.2)
    axis.legend()
    fig.supxlabel("1: equal per-factor retention; near 0: selective weaker-factor suppression. "
                  "This ratio is not MSE/MAE.\nWhiskers are min–max across seeds, not confidence intervals. "
                  "Metric definitions: SIGReg/docs/METRICS.md", fontsize=9)
    save(fig, directory, "robustness")


def plot_controls(directory, report):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), layout="constrained")
    for method, color in COLORS.items():
        for axis, groups, xvalues in [
            (axes[0], ["dimension_64", "batch_512", "batch_1024"], [32, 512, 1024]),
            (axes[1], ["anchor", "strong_weight"], [.05, .6]),
            (axes[2], ["anchor", "equal_correlations"], [0, 1])]:
            xs, ys, lower, upper = [], [], [], []
            for name, x in zip(groups, xvalues):
                if name not in report["groups"] or method not in report["groups"][name]["methods"]:
                    continue
                metric = report["groups"][name]["methods"][method]["weak_to_good_ratio"]
                xs.append(x); ys.append(metric["mean"])
                lower.append(metric["mean"]-metric["minimum"])
                upper.append(metric["maximum"]-metric["mean"])
            axis.errorbar(xs, ys, yerr=[lower,upper], marker="o", color=color, label=method, capsize=4)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([32,512,1024], ["32","512","1024"])
    axes[0].set_xlabel("Batch size N; d=64, λ=0.05")
    axes[0].set_title("Increasing batch size")
    axes[1].set_xticks([.05,.6], ["0.05","0.6"])
    axes[1].set_xlabel("Regularization weight λ; d=128, N=32")
    axes[1].set_title("Increasing regularization weight")
    axes[2].set_xticks([0,1], ["ρg=.6, ρb=.2", "ρg=ρb=.6"])
    axes[2].set_xlabel("View correlations; d=128, N=32")
    axes[2].set_title("Removing group asymmetry")
    for axis in axes:
        axis.set_ylabel("Weaker / stronger per-factor variance\nVb / Vg (dimensionless)")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Preservation and symmetry controls | means and full seed ranges", fontsize=14)
    fig.supxlabel("1: equal per-factor retention; near 0: selective weaker-factor suppression. "
                  "This ratio is not MSE/MAE.\nWhiskers are min–max across seeds, not standard errors. "
                  "Metric definitions: SIGReg/docs/METRICS.md", fontsize=10)
    save(fig, directory, "controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("SIGReg/results/empirical_campaign"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    report, runs = summarize(args.directory)
    if not args.no_plots:
        plot_replication(args.directory, runs)
        plot_robustness(args.directory, report)
        plot_controls(args.directory, report)
    print(f"Completed {report['completed']}/{report['planned']}; "
          f"summed training time {report['total_training_seconds']:.1f}s")
    for name, group in report["groups"].items():
        fields = [f"{method}: weaker/stronger variance ratio={metrics['weak_to_good_ratio']['mean']:.6g}, "
                  f"participation ratio={metrics['effective_rank']['mean']:.2f}, seeds={metrics['variance_bad']['n']}"
                  for method, metrics in group["methods"].items()]
        print(name+" | "+" | ".join(fields))


if __name__ == "__main__":
    main()
