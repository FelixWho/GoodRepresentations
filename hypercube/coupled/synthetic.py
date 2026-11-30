"""One paired synthetic arm. M0–M2 are evaluated from archived weights."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from hypercube.coupled.core import (
    BASE,
    ROOT,
    load_model,
    losses,
    parameters,
    provenance,
    register,
    save_model,
    write_json,
)
from hypercube.exp2_factorization.factor_response import RESULTS, load_inputs, match, response_matrix
from hypercube.exp3_continuous.data import load_mixing, mixing_digest, sample_views
from hypercube.exp3_continuous.evaluation import evaluate as evaluate_continuous, r2
from hypercube.exp3_continuous.run import read_checkpoint
from hypercube.shared.evaluation import evaluate as evaluate_binary, quadratic
from hypercube.shared.model import encoder


def binary_data(archive, seed):
    inputs = archive / "exp2_factorization/inputs"
    proof = json.loads((inputs / "replay_verification.json").read_text())
    path = inputs / f"seed-{seed}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != proof["panel_sha256"][path.name]:
        raise ValueError("Binary input checksum mismatch")
    states, clean = load_inputs(path, seed, proof["generator_commit"])
    return states, clean, proof


def archive_binary(model, archive, proof, seed, method):
    (row,) = [r for r in proof["runs"] if r["seed"] == seed and r["method"] == BASE[method]]
    folder = archive / "runs" / row["run"]
    for filename, key in (("encoder.pt", "weights_sha256"), ("result.json", "record_sha256")):
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != row[key]:
            raise ValueError(f"Archive checksum mismatch: {folder / filename}")
    model.load_state_dict(torch.load(folder / "encoder.pt", map_location="cpu", weights_only=True))
    return json.loads((folder / "result.json").read_text())["metrics"]


def train(model, domain, data, seed, device, method, settings):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    data_rng = torch.Generator(device=device if domain == "binary" else "cpu").manual_seed(seed + 1000)
    proj = torch.Generator(device=device).manual_seed(seed + 2000)
    noise = torch.Generator(device=device).manual_seed(seed + 5000)
    for _ in range(600):
        if domain == "binary":
            x = data[torch.randint(16, (128,), generator=data_rng, device=device)]
            views = x + 0.1 * torch.randn(2, 128, 32, device=device, generator=data_rng)
        else:
            _, views = sample_views(data, 128, data_rng)
        terms = losses(model(views.to(device)), method, proj, noise, settings)
        opt.zero_grad()
        sum(terms).backward()
        opt.step()
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("Nonfinite synthetic weights")
    return model.cpu().eval()


@torch.no_grad()
def continuous_metrics(model, mixing, seed, out):
    metrics, grid, curves = evaluate_continuous(model, mixing, seed)
    panels = [
        sample_views(mixing, 4096, torch.Generator().manual_seed(seed + offset)) for offset in (10000, 20000)
    ]
    (sfit, fit), (stest, test) = panels

    def features(views):
        z = model(views[0]).double()
        return torch.cat([torch.ones_like(z[:, :1]), quadratic(z), z.square()], 1)

    weights = torch.linalg.lstsq(features(fit), sfit.double(), driver="gelsd").solution
    metrics["quadratic_r2"] = r2(features(test) @ weights, stest.double()).tolist()
    metrics["quadratic"] = sum(metrics["quadratic_r2"]) / 4
    z = model(test[0])
    metrics["marginal_quantiles"] = torch.quantile(z, torch.linspace(0, 1, 101), dim=0).tolist()
    write_json(out / "curves.json", dict(grid=grid.tolist(), responses=curves.tolist()))
    return metrics, curves.mean(1)


def run(domain, method, seed, archive, output, device, pilot):
    if domain == "binary" and method not in ("M0", "M1", "M3"):
        raise ValueError("Binary comparison uses M0, M1, M3")
    settings = parameters(method, pilot, domain)
    states, clean, proof = binary_data(archive, seed)
    mixing = load_mixing(seed, archive / "exp2_factorization/inputs")
    out = output / domain / method / f"seed-{seed}"
    config = dict(
        dataset=domain,
        method=method,
        seed=seed,
        steps=600,
        batch=128,
        lr=0.003,
        diffusion=settings,
        mixing=mixing_digest(mixing),
        device=device,
        **provenance(method),
    )
    register(out, config)
    torch.manual_seed(seed)
    model = encoder(4)
    historical = None
    if method in ("M3", "M4"):
        path = out / "encoder.pt"
        if path.exists():
            load_model(path, model, config)
        else:
            data = clean.to(device) if domain == "binary" else mixing
            model = train(model, domain, data, seed, device, method, settings)
            save_model(path, model, config)
    elif domain == "binary":
        historical = archive_binary(model, archive, proof, seed, method)
        (source,) = [r for r in proof["runs"] if r["seed"] == seed and r["method"] == BASE[method]]
        write_json(
            out / "archive.json",
            dict(
                run=source["run"], sha256=source["weights_sha256"], training_commit=proof["generator_commit"]
            ),
        )
    else:
        path = archive / "continuous-13edf5e" / BASE[method] / f"seed-{seed}" / "encoder.pt"
        model, meta, digest = read_checkpoint(path, seed)
        recorded = json.loads(path.with_name("metrics.json").read_text())
        if (
            meta["method"] != BASE[method]
            or meta["mixing_sha256"] != mixing_digest(mixing)
            or digest != recorded["checkpoint_sha256"]
        ):
            raise ValueError(f"Incorrect archived arm: {path}")
        write_json(out / "archive.json", dict(sha256=digest, training=meta))
    model.eval()
    if domain == "binary":
        if historical is None:
            historical, _ = evaluate_binary(
                model.to(device),
                states,
                clean.to(device),
                0.1,
                torch.zeros(16, 16, dtype=torch.bool),
                seed + 4000,
                final=True,
            )
        with torch.no_grad():
            raw = response_matrix(states, model.cpu()(clean))
        metrics = historical
    else:
        metrics, raw = continuous_metrics(model.cpu(), mixing, seed, out)
        metrics.update(coordinate=metrics["mean_coordinate_r2"], linear=metrics["mean_linear_r2"])
    if not raw.isfinite().all():
        raise ValueError("Nonfinite factor response")
    _, order, selectivity = match(raw)
    metrics.update(
        selectivity=selectivity,
        raw_response=raw.tolist(),
        assignment=list(order),
        alignment_unit_variance=metrics["alignment"] * (3 if method in ("M2", "M4") else 1),
    )
    write_json(out / "metrics.json", metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=("binary", "continuous"))
    p.add_argument("method", choices=BASE)
    p.add_argument("seed", type=int, choices=range(5))
    p.add_argument("--archive", type=Path, default=RESULTS)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--pilot", type=Path)
    a = p.parse_args()
    run(a.domain, a.method, a.seed, a.archive, a.output, a.device, a.pilot)
