"""Balanced fixed-background retrieval for the two composition operators and controls."""

from collections import defaultdict

import numpy as np

from hypercube.coupled.geometry import EPS
from hypercube.coupled.shapes import HOLDOUT, PAIRS
from hypercube.shared.report import plt, save, table


def examples(protocol):
    withheld = set(HOLDOUT) if protocol == "B" else set()
    for target, (hue, shape) in enumerate(PAIRS):
        for other_hue, other_shape in PAIRS:
            if other_hue == hue or other_shape == shape:
                continue
            a, b, c = (hue, other_shape), (other_hue, shape), (other_hue, other_shape)
            if withheld.isdisjoint((a, b, c)):
                yield target, PAIRS.index(a), PAIRS.index(b), PAIRS.index(c)


def evaluate(encode, pixels, plan, order, out):
    protocol = plan["protocol"]
    specs = np.array(list(examples(protocol)))
    target, a, b, c = specs.T
    split = np.array(["unseen" if protocol == "B" and PAIRS[t] in HOLDOUT else "seen" for t in target])
    floor_coord, object_coord = order[0], order[2]
    rows, pictures = [], {}
    for gi, gallery in enumerate(plan["galleries"]):
        ids = np.array(gallery)
        z = encode(ids)
        ops = dict(arithmetic=z[a] + z[b] - z[c], no_edit=z[b])
        if object_coord >= 0:
            ops["swap"] = z[b].copy()
            ops["swap"][:, object_coord] = z[a, object_coord]
            if floor_coord >= 0 and floor_coord != object_coord:
                ops["wrong_edit"] = z[b].copy()
                ops["wrong_edit"][:, floor_coord] = z[a, floor_coord]
        norm = np.linalg.norm(z[target] - z[b], axis=1)
        for name, prediction in ops.items():
            distances = np.linalg.norm(prediction[:, None, :] - z, axis=-1)
            nearest = distances.argmin(1)
            tied = np.isclose(distances, distances.min(1, keepdims=True), rtol=0, atol=1e-9)
            hits = tied[np.arange(len(target)), target] / tied.sum(1)
            error = np.linalg.norm(prediction - z[target], axis=1)
            for i, t in enumerate(target):
                rows.append(
                    dict(
                        gallery=gi,
                        split=split[i],
                        operator=name,
                        target=int(ids[t]),
                        a=int(ids[a[i]]),
                        b=int(ids[b[i]]),
                        c=int(ids[c[i]]),
                        retrieved=int(ids[nearest[i]]),
                        tied=int(tied[i].sum()),
                        hit=float(hits[i]),
                        target_distance=float(error[i]),
                        reference_distance=float(norm[i]),
                        normalized_error=float(error[i] / norm[i]) if norm[i] > EPS else None,
                    )
                )
            if gi == 0:
                for group in sorted(set(split)):
                    i = np.flatnonzero(split == group)[0]
                    pictures[group, name] = list(ids[[a[i], b[i], c[i], target[i], nearest[i]]])
    table(out / "composition.csv", rows)
    pools = defaultdict(list)
    for row in rows:
        pools[row["split"], row["operator"], row["target"]].append(row)
    # Weight target pairs equally even when different numbers of source triples are legal.
    summary = {}
    for group in sorted(set(split)):
        for name in ops:
            by_target = [v for (s, o, _), v in pools.items() if (s, o) == (group, name)]
            prefix = group + "_" + name
            summary[prefix + "_accuracy"] = float(
                np.mean([np.mean([r["hit"] for r in v]) for v in by_target])
            )
            means = []
            for v in by_target:
                errors = [r["normalized_error"] for r in v if r["normalized_error"] is not None]
                if errors:
                    means.append(np.mean(errors))
            summary[prefix + "_normalized_error"] = float(np.mean(means)) if means else None
            summary[prefix + "_undefined_errors"] = sum(
                r["normalized_error"] is None for v in by_target for r in v
            )
    for group in sorted(set(split)):
        ids = pictures[group, "arithmetic"]
        sample = dict(
            a=pixels[ids[0]],
            b=pixels[ids[1]],
            c=pixels[ids[2]],
            target=pixels[ids[3]],
            arithmetic=pixels[ids[4]],
        )
        if (group, "swap") in pictures:
            sample["swap"] = pixels[pictures[group, "swap"][4]]
        np.savez_compressed(out / f"composition-{group}.npz", **sample)
    fig, axes = plt.subplots(len(pictures), 5, figsize=(8, 1.45 * len(pictures)), squeeze=False)
    for i, ((group, op), images) in enumerate(pictures.items()):
        for ax, image in zip(axes[i], images):
            ax.imshow(pixels[image])
            ax.set(xticks=[], yticks=[])
        axes[i, 0].set_ylabel(group + "\n" + op)
    for ax, title in zip(axes[0], ("Hue source A", "Shape source B", "Reference C", "Target", "Retrieved")):
        ax.set_title(title, fontsize=9)
    save(fig, out / "composition.png")
    return summary
