from collections import defaultdict
import csv
from dataclasses import asdict, replace
import json
import math
from statistics import mean, stdev

from scipy.stats import t

from blockwise.shared.config import Config
from blockwise.shared.runner import check_source, run_dir, write_json


def read(path):
    return json.loads(path.read_text())


def csv_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    center = mean(values)
    if len(values) == 1:
        return center, None, None
    radius = t.ppf(0.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
    return center, center - radius, center + radius


def select(configs, root, out, experiment):
    """Select once across paired seeds. Only validation metrics enter this function."""
    candidates = defaultdict(list)
    raw = []
    for cfg in configs:
        path = run_dir(root, cfg)
        if not (path / "final.pt").exists():
            raise ValueError(f"incomplete grid: missing training checkpoint at {path}")
        check_source(path)
        history = read(path / "validation.json")
        for row in history:
            raw.append({**asdict(cfg), **row})
        candidates[replace(cfg, seed=0)].append((cfg, history[-1]))
    csv_table(out / "validation_grid.csv", raw)

    def score(candidate):
        rows = [row for _, row in candidates[candidate]]
        if candidate.dataset == "cifar100":
            return (-mean(r["backbone_linear_100"] for r in rows),)
        alignment = mean(r["heldout_alignment"] for r in rows)
        # Prefer candidates within the predeclared alignment cap, then lowest SW2.
        return (max(0.0, alignment - 0.01), mean(r["sw2_b8"] for r in rows))

    groups = defaultdict(list)
    for candidate in candidates:
        key = (candidate.dataset, candidate.dim, candidate.method, candidate.block, candidate.mu)
        groups[key].append(candidate)

    chosen = defaultdict(list)
    def include(candidate, role):
        for cfg, _ in candidates[candidate]:
            chosen[cfg].append(role)

    for (dataset, dim, method, block, mu), options in groups.items():
        primary = block == 8 and (method != "block_cov" or mu == 1.0)
        if primary:
            include(min(options, key=score), "methods")
        if experiment != "exp4_ablations":
            continue
        baseline = min(groups[(dataset, dim, "block", 8, 0.0)], key=score)
        if method == "block" or method == "block_cov":
            fixed = next(c for c in options if c.weight == baseline.weight)
            if method == "block":
                include(fixed, "block_size")
            if block == 8:
                include(fixed, "covariance_strength")

    write_json(out / "selection.json", [{"config": asdict(c), "comparisons": roles}
                                        for c, roles in chosen.items()])
    return chosen


def curves(path, curves_by_name, xlabel, ylabel):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, points in curves_by_name.items():
        xs, ys, lows, highs = [], [], [], []
        for _, pairs in sorted(points.items()):
            center, lo, hi = interval([y for _, y in pairs])
            xs.append(mean(x for x, _ in pairs))
            ys.append(center)
            lows.append(lo)
            highs.append(hi)
        line, = ax.plot(xs, ys, marker="o", label=name)
        if all(v is not None for v in lows):
            ax.fill_between(xs, lows, highs, color=line.get_color(), alpha=0.12)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_plots(rows, history, out):
    def plot(filename, observations, x, y, xlabel, ylabel, group="method", order=None):
        values = defaultdict(lambda: defaultdict(list))
        for row in observations:
            if row.get(x) is not None and row.get(y) is not None:
                values[str(row[group])][row[order or x]].append((row[x], row[y]))
        if values:
            curves(out / filename, values, xlabel, ylabel)

    primary = [r for r in rows if r["comparison"] == "methods"]
    for dataset in sorted({r["dataset"] for r in primary}):
        final = [r for r in primary if r["dataset"] == dataset]
        if dataset == "laplace":
            for metric in ("sw2_b8", "mmd2_1_b8", "cov_error_b8"):
                points = final + [dict(r, method="Gaussian floor", **{metric: r["floor_" + metric]})
                                  for r in final if r["method"] == "full"]
                plot(f"{metric}_by_dimension.png", points, "dim", metric, "Embedding dimension", metric)
        if dataset == "cifar100":
            for space in ("backbone", "head"):
                points = []
                for r in final:
                    for fraction in (1, 10, 100):
                        points.append(dict(r, labels=r[f"{space}_n_{fraction}"],
                                           accuracy=r[f"{space}_linear_{fraction}"]))
                plot(f"{space}_few_label.png", points, "labels", "accuracy",
                     "Labeled training images", "Test top-1 accuracy")

        for dim in sorted({r["dim"] for r in final}):
            trace = [r for r in history if r["dataset"] == dataset and r["dim"] == dim]
            if dataset == "laplace":
                metrics = ("sw2_b8", "mmd2_1_b8", "heldout_alignment")
                for metric in metrics:
                    plot(f"{metric}_by_time_d{dim}.png", trace, "train_seconds", metric,
                         "Pretraining seconds", f"Validation {metric}", order="checkpoint")
            else:
                for space in ("backbone", "head"):
                    for x in ("epoch", "gpu_hours"):
                        plot(f"{space}_accuracy_by_{x}.png", trace, x, f"{space}_linear_100",
                             x.replace("_", " "), "Validation linear top-1 accuracy", order="checkpoint")


def heatmaps(chosen, root, out):
    import matplotlib.pyplot as plt
    import torch

    selected = [c for c, roles in chosen.items() if "methods" in roles and
                c.dataset == "laplace" and c.dim == 128 and c.method in ("full", "block")]
    if not selected:
        return
    seed = min(c.seed for c in selected)
    selected = [c for c in selected if c.seed == seed]
    covariances = [torch.load(run_dir(root, c) / "test_covariance.pt", weights_only=True)
                   for c in selected]
    limit = max(float(cov.abs().max()) for cov in covariances) or 1.0
    fig, axes = plt.subplots(1, len(selected), figsize=(8, 4), layout="constrained")
    for ax, cfg, cov in zip(axes, selected, covariances):
        image = ax.imshow(cov, vmin=-limit, vmax=limit, cmap="RdBu_r", interpolation="nearest")
        for edge in range(8, 128, 8):
            ax.axhline(edge - 0.5, color="black", linewidth=0.25)
            ax.axvline(edge - 0.5, color="black", linewidth=0.25)
        ax.set_title(f"{cfg.method}, seed {seed}")
    fig.colorbar(image, ax=axes, label="Held-out covariance")
    fig.savefig(out / "covariance_d128.png", dpi=150)
    plt.close(fig)


def ablation_plots(rows, out):
    native = [r for r in rows if r["dataset"] == "laplace" and r["comparison"] == "block_size"]
    for metric in ("sw2", "mmd2_1", "cov_error"):
        series = defaultdict(lambda: defaultdict(list))
        for r in native:
            b = r["block"]
            for label, prefix in (("Learned blocks", ""), ("Gaussian floor", "floor_")):
                series[label][b].append((b, r[f"{prefix}{metric}_b{b}"]))
        if series:
            curves(out / f"native_{metric}_by_block_size.png", series, "Training block size",
                   f"Held-out {metric} at the training block size")
    for role, x in (("block_size", "block"), ("covariance_strength", "mu")):
        for dataset, metric in (("laplace", "sw2_b8"), ("laplace", "mmd2_1_b8"),
                                ("cifar100", "backbone_linear_100"), ("cifar100", "backbone_knn")):
            points = defaultdict(list)
            for r in rows:
                if r["comparison"] == role and r["dataset"] == dataset:
                    points[r[x]].append((r[x], r[metric]))
            if points:
                curves(out / f"{dataset}_{metric}_by_{role}.png", {dataset: points},
                       role.replace("_", " "), f"Test {metric}")


def report(chosen, root, out, experiment):
    final, traces = [], []
    for cfg, roles in chosen.items():
        path = run_dir(root, cfg)
        if not (path / "test.json").exists():
            raise ValueError(f"run the test stage first: missing {path / 'test.json'}")
        history = read(path / "validation.json")
        last = history[-1]
        timing = {k: last[k] for k in ("step", "epoch", "alignment", "train_seconds",
                                       "gpu_hours", "peak_gpu_bytes")}
        for role in roles:
            final.append({**asdict(cfg), "comparison": role, **timing, **read(path / "test.json")})
        if "methods" in roles:
            traces.extend({**asdict(cfg), **row} for row in history)
    csv_table(out / "test_by_seed.csv", final)

    groups = defaultdict(list)
    keys = ("dataset", "dim", "method", "block", "weight", "mu", "mean_weight",
            "covariance_weight", "budget", "comparison")
    for row in final:
        groups[tuple(row[k] for k in keys)].append(row)
    summary = []
    for group, records in groups.items():
        for metric, value in records[0].items():
            if metric in Config.__dataclass_fields__ or not isinstance(value, (float, int)):
                continue
            center, lo, hi = interval([r[metric] for r in records])
            summary.append({**dict(zip(keys, group)), "metric": metric, "n_seeds": len(records),
                            "mean": center, "ci95_low": lo, "ci95_high": hi})
    csv_table(out / "comparison.csv", summary)
    comparison_plots(final, traces, out)
    if experiment == "exp1_contract":
        from blockwise.exp1_contract.checkpoints import checkpoint_plots
        checkpoint_plots(out)
    heatmaps(chosen, root, out)
    if experiment == "exp4_ablations":
        ablation_plots(final, out)
