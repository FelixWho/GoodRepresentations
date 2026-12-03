"""Calibration, frozen probes and controlled factor sweeps on Shapes3D."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from hypercube.coupled.core import write_json
from hypercube.coupled.shapes import FACTORS, factors
from hypercube.shared.report import plt, save, table

EPS = 1e-6


def responses(encode, panels):
    raw = []
    for sweeps in panels:
        changes = []
        for ids in sweeps:
            z = encode(ids)
            a, b = np.triu_indices(len(z), 1)
            changes.append(np.abs(z[a] - z[b]).mean(0))
        raw.append(np.mean(changes, axis=0))
    return np.asarray(raw)


def shares(raw):
    total = raw.sum(1, keepdims=True)
    return np.divide(raw, total, out=np.zeros_like(raw), where=total > EPS)


def assignment(encode, panels):
    raw = responses(encode, panels)
    _, order = linear_sum_assignment(-shares(raw))
    # An unresponsive calibration factor cannot identify its coordinate.
    order[raw.sum(1) <= EPS] = -1
    return raw, order


def probe_metrics(encode, plan, order, levels, *, linear_columns=range(6)):
    fit, test = plan["probe_fit"], plan["probe_test"]
    scaler = StandardScaler().fit(encode(fit))
    x, q = scaler.transform(encode(fit)), scaler.transform(encode(test))
    fit_codes, test_codes = factors(fit), factors(test)
    scores = {}
    for i, name in enumerate(FACTORS):
        probes = {"linear": linear_columns}
        if order is not None:
            if order[i] < 0:
                scores[f"coordinate_{name}"] = None
            else:
                probes["coordinate"] = [order[i]]
        for label, columns in probes.items():
            model = LogisticRegression(max_iter=500) if name == "shape" else LinearRegression()
            values = np.asarray(levels[i])
            y, t = values[fit_codes[:, i]], values[test_codes[:, i]]
            model.fit(x[:, columns], y)
            scores[f"{label}_{name}"] = float(model.score(q[:, columns], t))
    return scores


def path_metrics(z, values, coord, *, squared_steps=False):
    start, end = z[0], z[-1]
    delta = end - start
    length = np.linalg.norm(delta)
    row = dict(endpoint=float(length), straightness=None, parameterization=None, assigned_share=None)
    steps = np.diff(z, axis=0)
    travel = (np.square(steps) if squared_steps else np.abs(steps)).sum(0)
    total_travel = travel.sum()
    if coord >= 0 and total_travel > 0:
        row["assigned_share"] = float(travel[coord] / total_travel)
    if length <= EPS:
        return row
    offset = z[1:-1] - start
    nearest = np.clip(offset @ delta / length**2, 0, 1)
    alpha = (values[1:-1] - values[0]) / (values[-1] - values[0])
    row["straightness"] = float(np.linalg.norm(offset - nearest[:, None] * delta, axis=1).mean() / length)
    row["parameterization"] = float(np.linalg.norm(offset - alpha[:, None] * delta, axis=1).mean() / length)
    return row


def evaluate(encode, pixels, plan, levels, order, out, *, squared_response=None):
    panels = plan["test_sweeps"]
    raw = responses(encode, panels) if squared_response is None else squared_response
    totals = raw.sum(1, keepdims=True)
    valid = totals[:, 0] > (EPS if squared_response is None else 0)
    normalized = np.divide(raw, totals, out=np.zeros_like(raw), where=valid[:, None])
    scores = probe_metrics(encode, plan, order, levels)
    scores["selectivity"] = (
        float(normalized[np.arange(6), order].mean()) if valid.all() and min(order) >= 0 else None
    )
    ordered = [scores["coordinate_" + f] for f in FACTORS if f != "shape"]
    scores["mean_ordered_coordinate_r2"] = float(np.mean(ordered)) if None not in ordered else None
    scores["mean_ordered_linear_r2"] = float(
        np.mean([scores["linear_" + f] for f in FACTORS if f != "shape"])
    )
    write_json(
        out / "responses.json",
        dict(
            raw=raw.tolist(),
            shares=np.where(valid[:, None], normalized, None).tolist(),
            negligible=(~valid).tolist(),
            assignment=order.tolist(),
        ),
    )
    curves, paths = [], []
    fig, axes = plt.subplots(6, 2, figsize=(12, 16), layout="constrained")
    trajectory, axis_grid = plt.subplots(2, 3, figsize=(10, 6))
    path_axes = iter(axis_grid.flat)
    for i, name in enumerate(FACTORS):
        for j, ids in enumerate(panels[i]):
            z = encode(ids)
            values = np.asarray(levels[i])[factors(ids)[:, i]]
            curves.extend(
                dict(
                    factor=name,
                    sweep=j,
                    image=k,
                    value=float(v),
                    **{f"z{a}": float(b) for a, b in enumerate(vec)},
                )
                for k, v, vec in zip(ids, values, z)
            )
            if name != "shape":
                paths.append(dict(factor=name, sweep=j, **path_metrics(z, values, order[i], squared_steps=squared_response is not None)))
            if j:
                continue
            axes[i, 0].imshow(np.concatenate(pixels[ids], axis=1))
            axes[i, 0].axis("off")
            axes[i, 0].set_title(name)
            axes[i, 1].plot(values, z)
            axes[i, 1].set(xlabel=name, ylabel="Embedding coordinate")
            if i == 0:
                axes[i, 1].legend([f"z{a}" for a in range(6)], ncol=3)
            if name != "shape":
                ax = next(path_axes)
                offset = z - z[0]
                basis = np.linalg.svd(offset, full_matrices=False)[2][:2]
                xy = offset @ basis.T
                ax.plot(*xy.T, "o-", label="Encoded sweep")
                ax.plot(*xy[[0, -1]].T, "--", label="Endpoint segment")
                ax.set(
                    title=name, xlabel="Projected dimension 1", ylabel="Projected dimension 2", aspect="equal"
                )
    next(path_axes).axis("off")
    axis_grid.flat[0].legend(fontsize=7)
    fig.savefig(out / "factor_sweeps.png", dpi=125)
    plt.close(fig)
    save(trajectory, out / "trajectories.png")
    table(out / "sweeps.csv", curves)
    table(out / "interpolation.csv", paths)
    for name in FACTORS:
        group = [p for p in paths if p["factor"] == name]
        if group:
            scores[name + "_degenerate_paths"] = sum(p["straightness"] is None for p in group)
            for metric in ("straightness", "parameterization", "endpoint", "assigned_share"):
                vals = [p[metric] for p in group if p[metric] is not None]
                scores[name + "_" + metric] = float(np.mean(vals)) if vals else None
    return scores
