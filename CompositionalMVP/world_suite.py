"""Fixed-budget comparison across seven worlds and two observation families."""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from experiment import Predictor, tensor, whiten_fit
from worlds import WORLDS, Sensor


def make_dataset(world, sensor_kind, seed, ntrain=4096, ntest=1024):
    # Same states for the two sensor kinds; sensor randomness is independent.
    rng = np.random.default_rng(seed)
    sensor = Sensor(world.dim, sensor_kind, np.random.default_rng(seed+87654))
    data = {}
    for split, n in [("train", ntrain), ("val", ntest), ("id", ntest), ("ood", ntest)]:
        s = world.sample(rng, n, split)
        future = world.step(s)
        data[split] = dict(s=s, future=future, rawx=sensor(s), rawy=sensor(future))
    mean, wm, wi = whiten_fit(data["train"]["rawy"])
    xm, xs = data["train"]["rawx"].mean(0), data["train"]["rawx"].std(0)
    for ds in data.values():
        ds["x"] = np.column_stack([(ds["rawx"]-xm)/xs, rng.normal(size=(len(ds["s"]), 2))])
        ds["y"] = (ds["rawy"]-mean)@wm
    meta = dict(mean=mean, whiten=wm, unwhiten=wi, xmean=xm, xstd=xs)
    return data, sensor, meta


def fit_probes(u, factors):
    # Assignment and regression coefficients fitted ONCE using training data.
    uc, sc = u-u.mean(0), factors-factors.mean(0)
    corr = (uc.T@sc)/np.maximum(np.sqrt((uc*uc).sum(0)[:, None]*(sc*sc).sum(0)), 1e-15)
    rows, cols = linear_sum_assignment(-corr*corr)
    pairs = []
    for row, col in zip(rows, cols):
        x = np.column_stack([np.ones(len(u)), u[:, row]])
        coef = np.linalg.lstsq(x, factors[:, col], rcond=None)[0]
        pairs.append((int(row), int(col), coef))
    multivariate = np.linalg.lstsq(np.column_stack([np.ones(len(u)), u]), factors, rcond=None)[0]
    return pairs, multivariate


def probe_scores(u, factors, probes):
    pairs, multi = probes
    r2 = []
    for row, col, coef in pairs:
        pred = coef[0]+coef[1]*u[:, row]
        r2.append(1-float(np.mean((pred-factors[:, col])**2))/max(float(np.var(factors[:, col])), 1e-15))
    prediction = np.column_stack([np.ones(len(u)), u])@multi
    multir2 = 1-((prediction-factors)**2).mean(0)/np.maximum(factors.var(0), 1e-15)
    return dict(factor_r2=float(np.mean(r2)), factor_r2_each=r2,
                multivariate_factor_r2=float(np.mean(multir2)))


@torch.no_grad()
def evaluate(model, data, sensor, meta):
    arrays = {split: tuple(t.numpy() for t in model(tensor(ds["x"]))) for split, ds in data.items()}
    # Reference is the next-step state because the encoder can absorb the step.
    probes = fit_probes(arrays["train"][1], data["train"]["future"])
    scores = {}
    for split, ds in data.items():
        pred, u = arrays[split]
        score = dict(nmse=float(np.mean((pred-ds["y"])**2)/np.mean(ds["y"]**2)),
                     mse=float(np.mean((pred-ds["y"])**2)),
                     **probe_scores(u, ds["future"], probes))
        raw = pred@meta["unwhiten"]+meta["mean"]
        score["physical_mse"] = float(np.mean((sensor.decode_state(raw)-ds["future"])**2))
        score["latent_eigenvalues"] = np.linalg.eigvalsh(np.cov(u.T)).tolist()
        if model.method == "cross":
            phi = model.phi(tensor(u))
            phi[:, u.shape[1]:] = 0
            score["interaction_ablated_nmse"] = float(np.mean((model.head(phi).numpy()-ds["y"])**2)/np.mean(ds["y"]**2))
        scores[split] = score
    return scores, dict(assignment=[dict(coordinate=r, factor=c, coefficients=a.tolist()) for r, c, a in probes[0]])


@torch.no_grad()
def rollout(model, ds, world, sensor, meta):
    truth = ds["s"][:128].copy()
    predicted = sensor(truth)
    initial = predicted.copy()
    sensor_errors, physical_errors, persistence = [], [], []
    for _ in range(20):
        truth = world.step(truth)
        target = (sensor(truth)-meta["mean"])@meta["whiten"]
        x = np.column_stack([(predicted-meta["xmean"])/meta["xstd"], np.zeros((len(predicted), 2))])
        pred, _ = model(tensor(x))
        predicted = pred.numpy()@meta["unwhiten"]+meta["mean"]
        sensor_errors.append(float(np.mean((pred.numpy()-target)**2)/np.mean(target**2)))
        physical_errors.append(float(np.mean((sensor.decode_state(predicted)-truth)**2)))
        p = (initial-meta["mean"])@meta["whiten"]
        persistence.append(float(np.mean((p-target)**2)/np.mean(target**2)))
    return dict(sensor_nmse=sensor_errors, physical_mse=physical_errors, persistence_sensor_nmse=persistence)


def baselines(data, sensor, meta):
    train = data["train"]
    w = np.linalg.lstsq(np.column_stack([np.ones(len(train["x"])), train["x"]]), train["y"], rcond=None)[0]
    out = {}
    for split, ds in data.items():
        p = (ds["rawx"]-meta["mean"])@meta["whiten"]
        linear = np.column_stack([np.ones(len(ds["x"])), ds["x"]])@w
        out[split] = {name: float(np.mean((value-ds["y"])**2)/np.mean(ds["y"]**2))
                      for name, value in [("persistence_nmse", p), ("direct_linear_nmse", linear)]}
    return out


def train(data, world, sensor, meta, method, seed, args, output):
    start = time.monotonic()
    torch.manual_seed(seed)
    model = Predictor(data["train"]["x"].shape[1], sensor.output_dim, method, args.primitives)
    if method == "mlp":
        # Match the cross-product decoder's parameter count approximately.
        m = args.primitives*(args.primitives+1)//2
        width = max(4, round(m*sensor.output_dim/(args.primitives+sensor.output_dim+1)))
        model.head = nn.Sequential(nn.Linear(args.primitives, width), nn.Tanh(), nn.Linear(width, sensor.output_dim))
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    tx, ty = tensor(data["train"]["x"]), tensor(data["train"]["y"])
    vx, vy = tensor(data["val"]["x"]), tensor(data["val"]["y"])
    g = torch.Generator().manual_seed(seed+10000)
    best, checkpoint, history = float("inf"), None, []
    for it in range(1, args.steps+1):
        idx = torch.randint(len(tx), (256,), generator=g)
        predictions, codes = [], []
        for _ in range(2):
            view = tx[idx] + .01*torch.randn(tx[idx].shape, generator=g)
            view[:, -2:] = torch.randn((len(view), 2), generator=g)
            pred, u = model(view)
            predictions.append(pred)
            codes.append(u)
        fidelity = sum((pred-ty[idx]).square().mean() for pred in predictions)/2
        loss = fidelity + .1*(codes[0]-codes[1]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if it % 200 == 0 or it == args.steps:
            with torch.no_grad():
                val = float((model(vx)[0]-vy).square().mean())
            history.append(dict(step=it, val_mse=val))
            if val < best:
                best, checkpoint = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(checkpoint)
    model.eval()
    scores, probes = evaluate(model, data, sensor, meta)
    result = dict(world=world.name, sensor=sensor.kind, seed=seed, method=method,
                  primitive_dim=args.primitives, state_dim=world.dim, output_dim=sensor.output_dim,
                  parameters=sum(p.numel() for p in model.parameters()), scores=scores, probes=probes,
                  rollouts={split: rollout(model, data[split], world, sensor, meta) for split in ("id", "ood")},
                  elapsed_seconds=time.monotonic()-start, history=history)
    name = f"{world.name}_{sensor.kind}_{seed}_{method}"
    torch.save(model.state_dict(), output/f"{name}.pt")
    (output/f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"{name}: prediction={scores['ood']['nmse']:.3f}, "
          f"recovery={scores['id']['factor_r2']:.3f}, {result['elapsed_seconds']:.1f}s", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", nargs="+", choices=list(WORLDS), default=list(WORLDS))
    p.add_argument("--sensors", nargs="+", choices=["cross", "fourier"], default=["cross", "fourier"])
    p.add_argument("--methods", nargs="+", choices=["cross", "quadratic", "mlp"], default=["cross", "quadratic", "mlp"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--primitives", type=int, default=5)
    p.add_argument("--ntrain", type=int, default=4096)
    p.add_argument("--ntest", type=int, default=1024)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.steps < 1 or args.primitives < 4 or args.ntrain < 64 or args.ntest < 32:
        p.error("Require positive steps, >=4 primitives, >=64 train, >=32 test")
    if args.output.exists():
        p.error("Output already exists; choose a fresh directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    config = vars(args).copy()
    config["output"] = str(args.output)
    config.update(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  worlds_spec=[asdict(WORLDS[w]) for w in args.worlds],
                  design="paired sensor/data and model seed; five-coordinate budget; train-only probe assignment",
                  source_hashes={})
    sources = args.output/"sources"
    sources.mkdir()
    for name in ("experiment.py", "worlds.py", "world_suite.py", "test_worlds.py", "test_suite.py", "summarize_suite.py"):
        source = Path(__file__).with_name(name)
        if source.exists():
            shutil.copy2(source, sources/name)
            config["source_hashes"][name] = hashlib.sha256(source.read_bytes()).hexdigest()
    (args.output/"config.json").write_text(json.dumps(config, indent=2))
    results, controls = [], {}
    for name in args.worlds:
        world = WORLDS[name]
        for sensor_kind in args.sensors:
            for seed in args.seeds:
                dataset, sensor, meta = make_dataset(world, sensor_kind, 20261102+1000*seed, args.ntrain, args.ntest)
                key = f"{name}_{sensor_kind}_{seed}"
                np.savez_compressed(args.output/f"{key}_data.npz",
                                    **{f"{split}_{k}": v for split, ds in dataset.items() for k, v in ds.items()},
                                    **meta, sensor_rotation=sensor.rotation, sensor_frequency=sensor.frequency,
                                    sensor_phase=sensor.phase)
                controls[key] = baselines(dataset, sensor, meta)
                (args.output/"controls.json").write_text(json.dumps(controls, indent=2))
                for method in args.methods:
                    results.append(train(dataset, world, sensor, meta, method, seed, args, args.output))
                    (args.output/"results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
