"""Evaluate the response to each single-factor flip in the original Experiment 2 encoders."""
import argparse
import csv
from itertools import combinations, permutations, product
import json
from math import isclose
from pathlib import Path
from pickle import UnpicklingError
from statistics import mean, stdev

import torch

from hypercube.shared.model import encoder

RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = {"sigreg": ("Full SIGReg", 0.08), "moments": ("Hypercube + moments", 4.0)}
STATES = list(product((-1, 1), repeat=4))
MIN_RESPONSE = 1e-6  # Absolute row sum, in the original embedding units.


def load_inputs(path, seed, commit):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(snapshot, dict):
        raise ValueError(f"{path}: expected a snapshot dictionary")
    required = {"states", "clean"} if "clean" in snapshot else {"A", "B", "alpha"}
    missing = (required | {"seed", "geometry", "commit"}) - snapshot.keys()
    if missing:
        raise ValueError(f"{path}: missing fields {sorted(missing)}")
    if (snapshot["seed"], snapshot["geometry"], snapshot["commit"]) != (seed, "easy", commit):
        raise ValueError(f"{path}: snapshot does not match the original run")
    if "clean" in snapshot:
        states, clean = snapshot["states"], snapshot["clean"]
    else:
        a, b = snapshot["A"], snapshot["B"]
        if not all(isinstance(x, torch.Tensor) for x in (a, b)):
            raise ValueError(f"{path}: expected A and B tensors")
        if a.shape != (32, 4) or b.shape != (32, 6) or not isclose(snapshot["alpha"], 0.15, abs_tol=1e-7):
            raise ValueError(f"{path}: expected the original easy-geometry A, B and alpha")
        states = torch.tensor(STATES, dtype=a.dtype)
        interactions = torch.stack([states[:, i] * states[:, j] for i, j in combinations(range(4), 2)], 1)
        clean = states @ a.T + snapshot["alpha"] * interactions @ b.T
    if not all(isinstance(x, torch.Tensor) for x in (states, clean)):
        raise ValueError(f"{path}: expected states and clean tensors")
    if clean.shape != (16, 32) or not torch.isfinite(clean).all():
        raise ValueError(f"{path}: expected 16 finite, clean 32-dimensional observations")
    return states, clean.float()


def response_matrix(states, z):
    if states.shape != (16, 4):
        raise ValueError("Expected a 16 by 4 state tensor")
    index = {tuple(state): i for i, state in enumerate(states.tolist())}
    if set(index) != set(STATES):
        raise ValueError("Expected each of the 16 binary states exactly once")
    if z.shape != (16, 4) or not torch.isfinite(z).all():
        raise ValueError("Expected four finite encoder outputs per state")
    rows = []
    for factor in range(4):
        flipped = states.clone()
        flipped[:, factor] *= -1
        partners = [index[tuple(state)] for state in flipped.tolist()]
        rows.append((z - z[partners]).abs().mean(0))
    return torch.stack(rows)


def match(raw):
    totals = raw.sum(1, keepdim=True)
    valid = totals > MIN_RESPONSE
    shares = (raw / totals.clamp_min(MIN_RESPONSE)).masked_fill(~valid, float("nan"))
    # A missing row casts no vote in the display permutation.
    votes = shares.nan_to_num()
    order = max(permutations(range(4)), key=lambda p: votes[range(4), list(p)].sum().item())
    ordered = shares[:, list(order)]
    score = ordered.diag().mean().item() if valid.all() else None
    return ordered, order, score


@torch.inference_mode()
def evaluate_pair(results, panel, seed, pair):
    commit = pair["sigreg"]["commit"]
    states, clean = load_inputs(panel, seed, commit)
    trial = {}
    for method, row in pair.items():
        folder = results / "runs" / row["run"]
        record = json.loads((folder / "result.json").read_text())
        expected = dict(geometry="easy", method=method, strength=METHODS[method][1],
                        width=4, graph="none", mu=0, seed=seed, commit=commit, steps=600)
        if record["run"] != row["run"] or any(record["config"][k] != v for k, v in expected.items()):
            raise ValueError(f"{folder}: run does not match the original factorization setting")
        model = encoder(4).eval().requires_grad_(False)
        model.load_state_dict(torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True))
        raw = response_matrix(states, model(clean))
        ordered, order, score = match(raw)
        trial[method] = (row["run"], raw, ordered, order, score)
    return trial


def collect(results, inputs):
    pairs = {}
    with (results / "exp2_factorization/per_seed.csv").open() as file:
        for row in csv.DictReader(file):
            method = row["method"]
            if method not in METHODS or float(row["strength"]) != METHODS[method][1]:
                continue
            seed = int(row["seed"])
            pair = pairs.setdefault(seed, {})
            if method in pair:
                raise ValueError(f"Duplicate {method} run for seed {seed}")
            pair[method] = row

    trials, missing = {}, []
    for seed, pair in sorted(pairs.items()):
        absent = []
        panel = inputs / f"seed-{seed}.pt"
        if not panel.is_file():
            absent.append(str(panel))
        for method in METHODS:
            if method not in pair:
                absent.append(f"{method} run in the Experiment 2 manifest")
                continue
            folder = results / "runs" / pair[method]["run"]
            absent.extend(str(folder / name) for name in ("result.json", "encoder.pt")
                          if not (folder / name).is_file())
        if absent:
            missing.append(f"Seed {seed} missing " + ", ".join(absent))
            continue

        try:
            trials[seed] = evaluate_pair(results, panel, seed, pair)
        except (KeyError, ValueError, TypeError, RuntimeError, OSError, EOFError, UnpicklingError) as exc:
            missing.append(f"Seed {seed} could not load or evaluate its saved artifacts ({exc}).")
    return trials, missing


def write_results(trials, missing, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(trials), 2, squeeze=False, figsize=(8, 3.35 * len(trials)),
                             layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="lightgray")
    lines = ["# Matched response selectivity", "", "| Seed | Full SIGReg | Hypercube + moments |",
             "| --- | ---: | ---: |"]
    paired = []
    with (out / "raw_responses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "method", "run", "factor", "coord_1", "coord_2", "coord_3",
                         "coord_4", "total_response", "negligible", "assigned_coordinate"])
        for panels, (seed, pair) in zip(axes, trials.items()):
            scores = []
            for ax, (method, (label, _)) in zip(panels, METHODS.items()):
                run, raw, ordered, order, score = pair[method]
                scores.append(score)
                image = ax.imshow(ordered.numpy(), vmin=0, vmax=1, cmap=cmap)
                ax.set(title=f"{label} · seed {seed}", xlabel="Embedding coordinate (reordered)",
                       ylabel="Flipped factor", xticks=range(4), yticks=range(4),
                       xticklabels=[j + 1 for j in order], yticklabels=["A", "B", "C", "D"])
                for i, factor in enumerate("ABCD"):
                    total = raw[i].sum().item()
                    flagged = total <= MIN_RESPONSE
                    writer.writerow([seed, method, run, factor, *raw[i].tolist(), total, flagged,
                                     "" if flagged else order[i] + 1])
                    if flagged:
                        ax.text(1.5, i, "negligible", ha="center", va="center")
            cells = ["undefined" if s is None else f"{s:.4f}" for s in scores]
            lines.append(f"| {seed} | " + " | ".join(cells) + " |")
            if None not in scores:
                paired.append(scores)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Share of factor response", shrink=0.6)
    fig.savefig(out / "factor_response.png", dpi=160)
    plt.close(fig)

    if paired:
        means = [mean(col) for col in zip(*paired)]
        cells = [f"{m:.4f} ± {stdev(col):.4f}" if len(col) > 1 else f"{m:.4f} (SD unavailable)"
                 for m, col in zip(means, zip(*paired))]
        lines.append("| Mean ± sample SD | " + " | ".join(cells) + " |")
        gap = means[1] - means[0]
        if gap == 0:
            finding = "Both methods had equal mean matched response selectivity."
        else:
            winner = "Hypercube + moments" if gap > 0 else "Full SIGReg"
            finding = f"{winner} showed greater mean coordinate specialization on these flips (gap {abs(gap):.4g})."
        lines.extend(["", f"{finding} The comparison uses {len(paired)} paired seeds with defined scores."])
    else:
        lines.extend(["", "No pair has defined scores for both methods."])
    lines.extend(["", "Each cell in the heatmap is a share of one factor’s total response. "
                  "The CSV gives changes in embedding units before reordering. "
                  f"Row totals at or below {MIN_RESPONSE:g} are flagged and make the seed’s score undefined.",
                  "These measurements describe the 16 observed configurations. Generalization to new combinations remains untested."])
    if missing:
        lines.extend(["", "Unavailable pairs", "", *[f"- {m}" for m in missing]])
    (out / "results.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--inputs", type=Path, help="Directory containing original generator snapshots")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = args.inputs or args.results / "exp2_factorization/inputs"
    trials, missing = collect(args.results, inputs)
    if not trials:
        parser.exit(1, "No complete pairs to evaluate.\n" + "\n".join(missing) + "\n")
    out = args.output or args.results / "factor_response"
    write_results(trials, missing, out)
    print((out / "results.md").read_text())


if __name__ == "__main__":
    main()
