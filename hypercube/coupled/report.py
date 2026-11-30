"""Summarize the registered five-seed synthetic and three-seed image arms."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from hypercube.coupled.core import BASE, ROOT
from hypercube.shared.report import plt, save, table

DOMAINS = ("binary", "continuous", "cifar10", "shapes-A", "shapes-B")
SYNTHETIC = ("binary", "continuous")
METRICS = {
    "binary": ("coordinate", "linear", "quadratic", "selectivity", "alignment"),
    "continuous": (
        "coordinate",
        "linear",
        "quadratic",
        "selectivity",
        "alignment",
        "alignment_unit_variance",
    ),
    "cifar10": ("linear_top1", "knn20", "projection_top1", "alignment", "training_seconds"),
    "shapes-A": (
        "selectivity",
        "mean_ordered_coordinate_r2",
        "mean_ordered_linear_r2",
        "coordinate_shape",
        "linear_shape",
        "scale_straightness",
        "orientation_straightness",
    ),
}
METRICS["shapes-B"] = METRICS["shapes-A"]


def methods(domain):
    return ("M0", "M1", "M3") if domain == "binary" else tuple(BASE)


def read_runs(root):
    records, missing = {}, []
    for domain in DOMAINS:
        parent = root if domain in SYNTHETIC else root / "runs"
        for method in methods(domain):
            for seed in range(5 if domain in SYNTHETIC else 3):
                folder = parent / domain / method / f"seed-{seed}"
                exit_file = folder / "exit-code"
                failed = exit_file.exists() and int(exit_file.read_text()) != 0
                if failed or not (folder / "metrics.json").exists():
                    missing.append(
                        dict(
                            domain=domain, method=method, seed=seed, status="failed" if failed else "missing"
                        )
                    )
                    continue
                cfg = json.loads((folder / "config.json").read_text())
                if (cfg.get("domain", cfg.get("dataset")), cfg["method"], cfg["seed"]) != (
                    domain,
                    method,
                    seed,
                ) or cfg.get("smoke"):
                    raise ValueError(f"Unexpected run in {folder}")
                records[domain, method, seed] = (folder, json.loads((folder / "metrics.json").read_text()))
    return records, missing


def summarize(records):
    rows = []
    for domain in DOMAINS:
        for method in methods(domain):
            trials = [v for (d, m, _), (_, v) in records.items() if (d, m) == (domain, method)]
            keys = sorted(
                {k for trial in trials for k, v in trial.items() if isinstance(v, (int, float)) or v is None}
            )
            for key in keys:
                values = [r[key] for r in trials if r.get(key) is not None]
                rows.append(
                    dict(
                        domain=domain,
                        method=method,
                        metric=key,
                        n=len(values),
                        mean=mean(values) if values else None,
                        sd=stdev(values) if len(values) > 1 else None,
                    )
                )
    return rows


def heatmaps(root, records, domain):
    fig, axes = plt.subplots(5, len(methods(domain)), figsize=(3 * len(methods(domain)), 13), squeeze=False)
    for (d, m, s), (_, record) in records.items():
        if d != domain:
            continue
        ax = axes[s, methods(d).index(m)]
        raw = np.array(record["raw_response"])
        total = raw.sum(1, keepdims=True)
        shares = np.divide(raw, total, out=np.full_like(raw, np.nan), where=total > 1e-6)
        order = record["assignment"]
        im = ax.imshow(shares[:, order], vmin=0, vmax=1)
        ax.set(
            title=f"{m} · seed {s}",
            xticks=range(4),
            xticklabels=np.array(order) + 1,
            yticks=range(4),
            yticklabels=list("ABCD"),
        )
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Share of total response", shrink=0.7)
    fig.savefig(root / f"{domain}-heatmaps.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def score_plot(root, records, domains, metrics, name):
    fig, axes = plt.subplots(
        len(domains), len(metrics), figsize=(3.6 * len(metrics), 3.2 * len(domains)), squeeze=False
    )
    for domain, axis in zip(domains, axes):
        for ax, key in zip(axis, metrics):
            for i, method in enumerate(methods(domain)):
                ys = [
                    v[key]
                    for (d, m, s), (_, v) in records.items()
                    if (d, m) == (domain, method) and v.get(key) is not None
                ]
                if ys:
                    ax.scatter([i] * len(ys), ys, color="#5b8797")
                    ax.plot(i, mean(ys), "k_")
            ax.set(
                xticks=range(len(methods(domain))),
                xticklabels=methods(domain),
                title=domain,
                ylabel=key.replace("_", " "),
            )
    save(fig, root / name)


def shape_figures(root, records):
    made = []
    # Fix the illustrated seed and sweep before seeing any scores.
    examples = [(m, f) for (d, m, s), (f, _) in records.items() if d == "shapes-A" and s == 0]
    if examples:
        fig, axes = plt.subplots(len(examples), 2, figsize=(10, 2.2 * len(examples)), squeeze=False)
        traj, axes2 = plt.subplots(len(examples), 2, figsize=(8, 2.5 * len(examples)), squeeze=False)
        for (method, folder), (left, right), pair in zip(examples, axes, axes2):
            with np.load(folder / "hue-sweep.npz") as ex:
                left.imshow(np.concatenate(ex["images"], axis=1))
                left.set(xticks=[], yticks=[], ylabel=method)
                right.plot(ex["hue"], ex["z"])
                right.set(xlabel="Object hue", ylabel="Coordinate value")
            with (folder / "sweeps.csv").open() as f:
                sweeps = list(csv.DictReader(f))
            for ax, factor in zip(pair, ("scale", "orientation")):
                z = np.array(
                    [
                        [float(r[f"z{i}"]) for i in range(6)]
                        for r in sweeps
                        if r["factor"] == factor and r["sweep"] == "0"
                    ]
                )
                delta = z - z[0]
                xy = delta @ np.linalg.svd(delta, full_matrices=False)[2][:2].T
                ax.plot(*xy.T, "o-", label="Encoded")
                ax.plot(*xy[[0, -1]].T, "--", label="Straight segment")
                ax.set(title=method + " · " + factor, aspect="equal")
        axes[0, 1].legend([f"z{i}" for i in range(6)], ncol=3, fontsize=7)
        axes2[0, 0].legend(fontsize=7)
        save(fig, root / "figure3.png")
        save(traj, root / "figure4.png")
        made.extend([3, 4])
    examples = [
        (d, m, f, g)
        for (d, m, s), (f, _) in records.items()
        if d.startswith("shapes-") and s == 0
        for g in (("seen", "unseen") if d == "shapes-B" else ("seen",))
    ]
    if examples:
        fig, axes = plt.subplots(len(examples), 6, figsize=(8.5, 1.45 * len(examples)), squeeze=False)
        keys = ("a", "b", "c", "target", "swap", "arithmetic")
        for (d, m, f, g), line in zip(examples, axes):
            with np.load(f / f"composition-{g}.npz") as imgs:
                for ax, key in zip(line, keys):
                    if key in imgs:
                        ax.imshow(imgs[key])
                    ax.set(xticks=[], yticks=[])
            line[0].set_ylabel(f"{d[-1]} {m}\n{g}")
        for ax, title in zip(axes[0], ("A", "B", "C", "Target", "Swap", "Arithmetic")):
            ax.set_title(title)
        save(fig, root / "figure5.png")
        made.append(5)
    return made


def report(root):
    records, missing = read_runs(root)
    if not records:
        raise ValueError("No evaluated arms found")
    summary = summarize(records)
    table(root / "summary.csv", summary)
    table(
        root / "coverage.csv",
        [dict(domain=d, method=m, seed=s, status="complete") for d, m, s in records] + missing,
    )
    lines = [
        "# Coupled diffusion comparison",
        "",
        f"{len(records)} of {len(records)+len(missing)} method/seed arms evaluated. Entries are seed means ± sample SD. "
        "A single seed has no SD. Counts of defined measurements are recorded in summary.csv.",
        "",
    ]

    def metric_table(domain, keys):
        lookup = {(r["method"], r["metric"]): r for r in summary if r["domain"] == domain}
        lines.extend(["| Method | " + " | ".join(keys) + " |", "| --- |" + " ---: |" * len(keys)])
        for m in methods(domain):
            cells = []
            for k in keys:
                r = lookup.get((m, k))
                cell = "—" if not r or not r["n"] else f"{r['mean']:.3f}"
                if r and r["sd"] is not None:
                    cell += f" ± {r['sd']:.3f}"
                cells.append(cell)
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")

    for domain in DOMAINS:
        lines.extend(["## " + domain, ""])
        if METRICS[domain]:
            metric_table(domain, METRICS[domain])
        if domain.startswith("shapes"):
            for group in (("seen", "unseen") if domain == "shapes-B" else ("seen",)):
                for key in ("accuracy", "normalized_error"):
                    metric_table(
                        domain,
                        [f"{group}_{op}_{key}" for op in ("swap", "arithmetic", "no_edit", "wrong_edit")],
                    )
        if domain in SYNTHETIC and any(d == domain for d, _, _ in records):
            heatmaps(root, records, domain)
            lines.extend([f"![Matched response shares]({domain}-heatmaps.png)", ""])
    generated = shape_figures(root, records)
    if any(d in SYNTHETIC for d, _, _ in records):
        score_plot(root, records, SYNTHETIC, ("coordinate", "linear", "selectivity"), "figure1.png")
        generated.append(1)
    if any(d == "cifar10" for d, _, _ in records):
        score_plot(root, records, ("cifar10",), ("linear_top1", "knn20", "projection_top1"), "figure2.png")
        generated.append(2)
    for i, title in enumerate(
        (
            "Synthetic factor recovery",
            "CIFAR-10 accuracy (%)",
            "Object hue sweep",
            "Scale and orientation trajectories",
            "Composed-image retrieval",
        ),
        1,
    ):
        if i in generated:
            lines.extend([f"### Figure {i} · {title}", "", f"![{title}](figure{i}.png)", ""])
    paired = []
    for (d, m, s), (_, after) in records.items():
        if d not in SYNTHETIC or m not in ("M3", "M4"):
            continue
        base = {"M3": "M1", "M4": "M2"}[m]
        reference = records.get((d, base, s))
        if reference:
            before = reference[1]
            for key in ("coordinate", "selectivity", "alignment"):
                delta = None if None in (before[key], after[key]) else after[key] - before[key]
                paired.append(dict(domain=d, comparison=m + "−" + base, seed=s, metric=key, delta=delta))
    if paired:
        table(root / "paired.csv", paired)
        lines.extend(
            [
                "## Paired diffusion effects",
                "",
                "Deltas are diffusion minus its own baseline. "
                "Lower alignment is better. [Per-seed differences](paired.csv)",
                "",
                "| Dataset | Comparison | Metric | Mean delta | Seeds improved / defined |",
                "| --- | --- | --- | ---: | ---: |",
            ]
        )
        for domain, comparison, key in sorted({(r["domain"], r["comparison"], r["metric"]) for r in paired}):
            vals = [
                r["delta"]
                for r in paired
                if (r["domain"], r["comparison"], r["metric"]) == (domain, comparison, key)
                and r["delta"] is not None
            ]
            if vals:
                wins = sum(v < 0 if key == "alignment" else v > 0 for v in vals)
                lines.append(f"| {domain} | {comparison} | {key} | {mean(vals):+.4f} | {wins}/{len(vals)} |")
        lines.append("")
    lines.extend(["[All quantitative metrics](summary.csv) · [Seed coverage](coverage.csv)", ""])
    (root / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    report(p.parse_args().output)
