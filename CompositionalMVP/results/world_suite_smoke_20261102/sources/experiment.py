"""Small falsification benchmark for algebraically constrained prediction.

The frozen target is a train-whitened synthetic sensor, not a pretrained JEPA.
Ground-truth factors are used only for data generation and evaluation.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/compositional-mvp-matplotlib")
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn


def features_np(u, kind="cross"):
    parts = [u]
    if kind != "affine":
        parts += [u[:, i:i+1] * u[:, j:j+1]
                  for i, j in itertools.combinations(range(u.shape[1]), 2)]
    if kind == "quadratic":
        parts.append(u * u)
    return np.concatenate(parts, axis=1)


def step(s, world):
    if world == "one_factor":
        return s + .05 * s * (1 - s * s)
    # Normalized coordinates, with a positive physical z offset.
    physical = s * 12 + np.array([0., 0., 25.])

    def rhs(p):
        x, y, z = p.T
        return np.stack([10 * (y-x), x * (28-z)-y, x*y-(8/3)*z], axis=1)

    dt = .02
    a = rhs(physical)
    b = rhs(physical + dt*a/2)
    c = rhs(physical + dt*b/2)
    d = rhs(physical + dt*c)
    return (physical + dt*(a+2*b+2*c+d)/6 - [0, 0, 25]) / 12


def sensor(s, world, rotation):
    if world == "one_factor":
        raw = np.concatenate([s**i for i in range(1, 7)], axis=1)
    else:
        raw = features_np(s, "quadratic" if world == "lorenz_dense" else "cross")
    return raw @ rotation


def sample_states(rng, n, world, split):
    if world == "one_factor":
        # This is extrapolation, not a test of combinations of distinct factors.
        if split == "ood":
            return rng.uniform(.65, 1., (n, 1))
        return rng.uniform(-1., .65, (n, 1))
    pieces = []
    count = 0
    while count < n:
        s = rng.uniform(-1, 1, (2*n, 3))
        heldout = (s[:, 0] > 0) & (s[:, 1] > 0)
        s = s[heldout if split == "ood" else ~heldout]
        pieces.append(s)
        count += len(s)
    return np.concatenate(pieces)[:n]


def whiten_fit(y):
    mean = y.mean(0)
    cov = (y-mean).T @ (y-mean) / len(y)
    eig, vec = np.linalg.eigh(cov)
    if eig.min() <= 1e-10:
        raise ValueError("Target is numerically rank deficient")
    matrix = (vec / np.sqrt(eig)) @ vec.T
    inverse = (vec * np.sqrt(eig)) @ vec.T
    return mean, matrix, inverse


def make_data(world, ntrain=8192, ntest=2048, seed=20261102):
    rng = np.random.default_rng(seed)
    dim = 9 if world == "lorenz_dense" else 6
    rotation, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    data = {}
    for split, n in [("train", ntrain), ("val", ntest), ("id", ntest), ("ood", ntest)]:
        s = sample_states(rng, n, world, split)
        snext = step(s, world)
        rawx, rawy = sensor(s, world, rotation), sensor(snext, world, rotation)
        data[split] = dict(s=s, snext=snext, rawx=rawx, rawy=rawy)
    mean, wm, wi = whiten_fit(data["train"]["rawy"])
    xmean = data["train"]["rawx"].mean(0)
    xstd = data["train"]["rawx"].std(0)
    for split, ds in data.items():
        # Nuisances change independently in the two augmented views.
        cleanx = (ds["rawx"]-xmean) / xstd
        ds["x"] = np.concatenate([cleanx, rng.normal(size=(len(cleanx), 2))], axis=1)
        ds["y"] = (ds["rawy"]-mean) @ wm
    meta = dict(world=world, rotation=rotation, target_mean=mean,
                whiten=wm, unwhiten=wi, xmean=xmean, xstd=xstd)
    return data, meta


class Predictor(nn.Module):
    def __init__(self, input_dim, target_dim, method, primitives=3):
        super().__init__()
        self.method = method
        self.encoder = nn.Sequential(nn.Linear(input_dim, 32), nn.Tanh(),
                                     nn.Linear(32, primitives), nn.Tanh())
        self.pairs = list(itertools.combinations(range(primitives), 2))
        if method == "mlp":
            self.head = nn.Sequential(nn.Linear(primitives, 16), nn.Tanh(), nn.Linear(16, target_dim))
        else:
            nfeatures = primitives
            if method != "affine":
                nfeatures += len(self.pairs)
            if method == "quadratic":
                nfeatures += primitives
            self.head = nn.Linear(nfeatures, target_dim)

    def phi(self, u):
        if self.method == "affine":
            return u
        p = [u] + [u[:, i:i+1]*u[:, j:j+1] for i, j in self.pairs]
        if self.method == "quadratic":
            p.append(u*u)
        return torch.cat(p, dim=1)

    def forward(self, x):
        u = self.encoder(x)
        return self.head(u if self.method == "mlp" else self.phi(u)), u


def tensor(x):
    return torch.tensor(x, dtype=torch.float32)


def factor_alignment(u, s):
    # Single-coordinate linear recovery; no factor labels used in training.
    k = u.shape[1]
    c = np.corrcoef(np.concatenate([u, s], axis=1), rowvar=False)[:k, k:]
    c = np.nan_to_num(c)
    rows, cols = linear_sum_assignment(-c*c)
    return float(np.mean(c[rows, cols]**2)), (c*c).tolist()


@torch.no_grad()
def evaluate(model, ds):
    pred, u = model(tensor(ds["x"]))
    pred, u = pred.numpy(), u.numpy()
    error = np.mean((pred-ds["y"])**2)
    alignment, correlations = factor_alignment(u, ds["snext"])
    out = dict(mse_per_target_coordinate=float(error),
               nmse=float(error / np.mean(ds["y"]**2)),
               future_factor_alignment_r2=alignment, squared_correlations=correlations,
               latent_covariance_eigenvalues=np.linalg.eigvalsh(np.cov(u.T)).tolist())
    if model.method in ("cross", "cross_sparse", "quadratic"):
        p = model.phi(tensor(u))
        p[:, u.shape[1]:] = 0
        out["ablated_nmse"] = float(np.mean((model.head(p).numpy()-ds["y"])**2)
                                    / np.mean(ds["y"]**2))
    return out


@torch.no_grad()
def rollout(model, ds, meta, horizon=20):
    world = meta["world"]
    truth = ds["s"][:256].copy()
    prediction = ds["rawx"][:256].copy()
    errors = []
    physical_errors = []
    for _ in range(horizon):
        truth = step(truth, world)
        raw_truth = sensor(truth, world, meta["rotation"])
        x = np.concatenate([(prediction-meta["xmean"])/meta["xstd"],
                            np.zeros((len(prediction), 2))], axis=1)
        yhat, _ = model(tensor(x))
        prediction = yhat.numpy() @ meta["unwhiten"] + meta["target_mean"]
        target = (raw_truth-meta["target_mean"]) @ meta["whiten"]
        errors.append(float(np.mean((yhat.numpy()-target)**2) / np.mean(target**2)))
        # In these synthetic sensors the first raw features are the true state.
        decoded = prediction @ meta["rotation"].T
        physical_errors.append(float(np.mean((decoded[:, :truth.shape[1]]-truth)**2)))
    return dict(sensor_nmse=errors, normalized_physical_state_mse=physical_errors)


def capacity_oracle(data, world):
    # Uses FUTURE ground-truth factors. A decoder representability check only.
    def primitive(ds):
        s = ds["snext"]
        return np.concatenate([s, s*s, s**4], axis=1) if world == "one_factor" else s
    def design(ds):
        p = features_np(primitive(ds))
        return np.column_stack([np.ones(len(p)), p])
    w = np.linalg.lstsq(design(data["train"]), data["train"]["y"], rcond=None)[0]
    return {split: float(np.mean((design(ds)@w-ds["y"])**2)/np.mean(ds["y"]**2))
            for split, ds in data.items()}


def train_one(data, meta, method, seed, args, output):
    started = time.monotonic()
    torch.manual_seed(seed)
    model = Predictor(data["train"]["x"].shape[1], data["train"]["y"].shape[1], method, args.primitives)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    x, y = tensor(data["train"]["x"]), tensor(data["train"]["y"])
    g = torch.Generator().manual_seed(seed+10000)
    best, best_state, history = float("inf"), None, []
    for it in range(1, args.steps+1):
        idx = torch.randint(len(x), (args.batch_size,), generator=g)
        clean = x[idx]
        views = []
        for _ in range(2):
            v = clean + args.noise*torch.randn(clean.shape, generator=g)
            v[:, -2:] = torch.randn((len(v), 2), generator=g)
            views.append(v)
        pa, ua = model(views[0])
        pb, ub = model(views[1])
        fidelity = ((pa-y[idx]).square().mean()+(pb-y[idx]).square().mean())/2
        consistency = (ua-ub).square().mean()
        sparse = model.head.weight[:, args.primitives:].norm(dim=0).sum() if method == "cross_sparse" else 0.
        loss = fidelity + args.consistency*consistency + args.sparsity*sparse
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % args.eval_every == 0 or it == args.steps:
            with torch.no_grad():
                vp, _ = model(tensor(data["val"]["x"]))
                val = float((vp-tensor(data["val"]["y"])).square().mean())
            history.append(dict(step=it, validation_mse=val, training_loss=float(loss.detach())))
            if val < best:
                best, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    scores = {split: evaluate(model, ds) for split, ds in data.items()}
    rolls = {split: rollout(model, data[split], meta) for split in ("id", "ood")}
    result = dict(world=meta["world"], method=method, seed=seed, primitive_dim=args.primitives,
                  parameters=sum(p.numel() for p in model.parameters()),
                  elapsed_seconds=time.monotonic()-started, scores=scores, rollouts=rolls,
                  history=history)
    name = f"{meta['world']}_{method}_{seed}"
    torch.save(model.state_dict(), output / f"{name}.pt")
    (output / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"{name}: ID={scores['id']['nmse']:.4f} OOD={scores['ood']['nmse']:.4f} "
          f"alignment={scores['id']['future_factor_alignment_r2']:.3f} "
          f"seconds={result['elapsed_seconds']:.1f}", flush=True)
    return result


def plot_results(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    worlds = list(dict.fromkeys(r["world"] for r in results))
    methods = list(dict.fromkeys(r["method"] for r in results))
    fig, axes = plt.subplots(len(worlds), 3, figsize=(13, 3.6*len(worlds)), squeeze=False)
    for row, world in enumerate(worlds):
        for col, (split, metric) in enumerate([("id", "nmse"), ("ood", "nmse"),
                                               ("id", "future_factor_alignment_r2")]):
            vals = [[r["scores"][split][metric] for r in results
                     if r["world"] == world and r["method"] == method] for method in methods]
            ax = axes[row, col]
            means = [np.mean(v) for v in vals]
            ax.bar(range(len(methods)), means, color=["#8797a5", "#277da8", "#43aa8b", "#c89733", "#8e6caa"][:len(methods)])
            for i, v in enumerate(vals):
                ax.scatter(np.full(len(v), i), v, color="black", s=12, zorder=3)
            ax.set_xticks(range(len(methods)), methods, rotation=25, ha="right")
            ax.set_title(f"{world}: {split} {metric}")
            if metric == "nmse":
                ax.set_yscale("log")
            else:
                ax.set_ylim(0, 1.05)
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Pilot: prediction accuracy and coordinate recovery are separate outcomes", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "summary.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", nargs="+", default=["lorenz_cross", "lorenz_dense", "one_factor"])
    p.add_argument("--methods", nargs="+", default=["affine", "cross", "cross_sparse", "quadratic", "mlp"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--primitives", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--noise", type=float, default=.01)
    p.add_argument("--consistency", type=float, default=.1)
    p.add_argument("--sparsity", type=float, default=.001)
    p.add_argument("--output", type=Path, default=Path("CompositionalMVP/results/pilot"))
    args = p.parse_args()
    if args.steps < 1 or args.eval_every < 1 or args.primitives < 1:
        p.error("steps, eval-every and primitives must be positive")
    if args.output.exists():
        p.error("Choose a fresh output directory to preserve previous runs")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    config = vars(args).copy()
    config["output"] = str(args.output)
    config.update(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  device="cpu", data_seed=20261102)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    snapshots = args.output / "sources"
    snapshots.mkdir()
    for name in ("experiment.py", "controls.py", "test_experiment.py"):
        shutil.copy2(Path(__file__).with_name(name), snapshots / name)
    results, oracles = [], {}
    for world in args.worlds:
        data, meta = make_data(world)
        np.savez_compressed(args.output / f"{world}_data.npz",
                            **{f"{split}_{k}": v for split, ds in data.items() for k, v in ds.items()},
                            **{k: v for k, v in meta.items() if k != "world"})
        oracles[world] = capacity_oracle(data, world)
        for method in args.methods:
            for seed in args.seeds:
                results.append(train_one(data, meta, method, seed, args, args.output))
    (args.output / "results.json").write_text(json.dumps(dict(runs=results, capacity_oracles=oracles), indent=2))
    with (args.output / "metrics.csv").open("w", newline="") as f:
        fields = ["world", "method", "seed", "parameters", "id_nmse", "ood_nmse", "id_alignment_r2", "ood_rollout20_nmse"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(dict(world=r["world"], method=r["method"], seed=r["seed"], parameters=r["parameters"],
                            id_nmse=r["scores"]["id"]["nmse"], ood_nmse=r["scores"]["ood"]["nmse"],
                            id_alignment_r2=r["scores"]["id"]["future_factor_alignment_r2"],
                            ood_rollout20_nmse=r["rollouts"]["ood"]["sensor_nmse"][-1]))
    plot_results(results, args.output)


if __name__ == "__main__":
    main()
