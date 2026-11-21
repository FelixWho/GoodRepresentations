"""Change one setting at a time in the supplied sketching.py X experiment."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sketching-matplotlib")

import numpy as np
import torch

from figure6 import diagnostics


BASE = dict(n=1000, d=1024, draw_d=1024, m=10, steps=20000, lr=5.0,
            optimizer="sgd", seed=7, projections="stream", quadrature="coarse",
            signs="randint")
CHANGES = {
    "baseline": {},
    "dimension_128": dict(d=128),
    "optimizer_adam": dict(optimizer="adam"),
    "lr_01": dict(lr=0.1),
    "steps_1520": dict(steps=1520),
    "seed_0": dict(seed=0),
    "projection_reseed": dict(projections="step"),
    "quadrature_fine": dict(quadrature="fine"),
    "signs_uniform": dict(signs="uniform"),
    # Each follow-up differs by one setting from the named preceding case.
    "adam_lr01": dict(optimizer="adam", lr=0.1),
    "adam_lr01_short": dict(optimizer="adam", lr=0.1, steps=1520),
}
PARENTS = {"adam_lr01": "lr_01", "adam_lr01_short": "adam_lr01"}


def reference_module(path):
    spec = importlib.util.spec_from_file_location("sketching_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initial_points(config, reference):
    rng = torch.Generator().manual_seed(config["seed"])
    if config["signs"] == "randint":
        x = reference.draw_data(config["n"], config["draw_d"], rng)
    else:
        x = torch.randn(config["n"], config["draw_d"], generator=rng)
        signs = (torch.rand(config["n"], generator=rng) > 0.5).float() * 2 - 1
        x[:, 1] = signs * x[:, 0]
    return x[:, :config["d"]].clone()


@torch.no_grad()
def measure(x, reference):
    # Common evaluation rule, independent of each run's training quadrature.
    rng = torch.Generator().manual_seed(9)
    a = torch.randn(BASE["draw_d"], 1024, generator=rng)[:x.shape[1]]
    a = a / a.norm(dim=0)
    result = reference.summarize(x)
    result.update(diagnostics(x, a))
    plane = x[:, :2].double()
    result["plane_mean_norm"] = plane.mean(0).norm().item()
    result["plane_variance_mean"] = plane.var(0).mean().item()
    result["max_abs_coordinate"] = x.abs().max().item()
    return result


def train(config, reference):
    before = initial_points(config, reference)
    x = before.clone().requires_grad_()
    loss_fn = reference.Sketching(config["draw_d"], config["m"], config["seed"] + 1)
    if config["quadrature"] == "fine":
        t = torch.linspace(0, 3, 17)
        loss_fn.frequencies = torch.cat((-t[1:].flip(0), t))
    optimizer_cls = torch.optim.SGD if config["optimizer"] == "sgd" else torch.optim.Adam
    optimizer = optimizer_cls([x], lr=config["lr"])
    start = measure(before, reference)
    history = []
    for step in range(config["steps"]):
        if config["projections"] == "step":
            loss_fn.generator.manual_seed(config["seed"] + step)
        a = loss_fn.sample_directions()
        if config["d"] != config["draw_d"]:
            a = a[:config["d"]]
            a = a / a.norm(dim=0)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn.directional_losses(x, a).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 1000 == 0 or step + 1 == config["steps"]:
            history.append(dict(step=step + 1, **reference.summarize(x.detach())))
    return before, x.detach(), dict(initial=start, final=measure(x.detach(), reference), history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CHANGES, default=list(CHANGES)[:9])
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results/local/x_ablation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = reference_module(args.source)
    torch.set_num_threads(2)
    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in args.cases:
        config = BASE | CHANGES[name]
        parent = PARENTS.get(name, "baseline")
        parent_config = BASE | CHANGES[parent]
        changes = {key: value for key, value in config.items() if parent_config[key] != value}
        assert len(changes) <= 1, (name, changes)
        path = args.output / name
        path.mkdir(exist_ok=True)
        provenance = dict(config=config, parent=parent, changes=changes,
                          source_sha256=source_hash, runner_sha256=code_hash)
        metrics_path = path / "metrics.json"
        if metrics_path.exists():
            saved = json.loads(metrics_path.read_text())
            assert all(saved[key] == value for key, value in provenance.items())
            print(name, "already complete", flush=True)
            continue
        print(name, "starting", changes, flush=True)
        before, after, metrics = train(config, reference)
        torch.save(dict(before=before, after=after), path / "samples.pt")
        metrics_path.write_text(json.dumps(provenance | metrics, indent=2) + "\n")
        final = metrics["final"]
        print(name, {key: final[key] for key in ("correlation_squared_x1_x2", "plane_mmd2",
                     "sliced_ep", "mean_squared_radius_over_d")}, flush=True)


if __name__ == "__main__":
    main()
