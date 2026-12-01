"""Shared objectives and run artifacts for the coupled-diffusion comparison."""

import json
import logging
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from hypercube.exp2_factorization.factor_response import RESULTS
from hypercube.exp3_continuous.objective import regularizer

ROOT = RESULTS / "coupled"
BASE = {"M0": "sigreg", "M1": "moments", "M2": "uniform_moments", "M3": "moments", "M4": "uniform_moments"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def register(folder, config):
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"Different run configuration in {folder}")
    write_json(path, config)


def save_model(path, model, config):
    temp = path.with_suffix(".tmp")
    torch.save({"config": config, "model": model.state_dict()}, temp)
    temp.replace(path)


def load_model(path, model, config):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["config"] != config:
        raise ValueError(f"Checkpoint configuration differs in {path}")
    model.load_state_dict(saved["model"])


def regularizer_weights(method):
    from hypercube.exp3_continuous.objective import BASELINES, COV_WEIGHT, UNIFORM_WEIGHT
    from hypercube.shared.model import VERTEX_WEIGHT

    name = BASE[method]
    if name == "sigreg":
        return dict(sigreg=BASELINES[name].strength, projections=32)
    if name == "moments":
        return dict(vertex=VERTEX_WEIGHT, moments=BASELINES[name].strength)
    return dict(uniform_w2=UNIFORM_WEIGHT, moments=COV_WEIGHT)


def provenance(method):
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return dict(base=BASE[method], weights=regularizer_weights(method), torch=str(torch.__version__), commit=commit)


def parameters(method, pilot, domain):
    if method in ("M3", "M4"):
        if pilot is None:
            raise ValueError("Supply the reviewed Phase 0 pilot with --pilot for diffusion training")
        record = json.loads(Path(pilot).read_text())
        if record["protocol"] != "paired-rbf-v1" or record["domain"] != domain or not record["checks_passed"]:
            raise ValueError("The pilot did not pass the mechanism checks")
        if domain.startswith("shapes-"):
            from hypercube.coupled.shapes import TRAINING_PAIR

            if record.get("training_pair") != TRAINING_PAIR:
                raise ValueError("Recalibrate the Shapes3D diffusion pilot with OU training pairs")
        values = record["settings"][BASE[method]]
        if not all(math.isfinite(values[k]) and values[k] > 0 for k in ("h", "sigma")):
            raise ValueError("Invalid diffusion settings")
        return values
    return None


@torch.no_grad()
def kernel(z, h):
    anchors = z.detach().double().mean(0)
    distances = torch.cdist(anchors, anchors, compute_mode="donot_use_mm_for_euclid_dist")
    return torch.exp(-distances.square() / (2 * h**2))


def finite_cholesky(k):
    try:
        chol, info = torch.linalg.cholesky_ex(k)
    except torch.linalg.LinAlgError:
        return None
    if info.item() == 0 and chol.isfinite().all():
        return chol
    return None


@torch.no_grad()
def factorize(k):
    if not k.isfinite().all():
        raise ValueError("Nonfinite diffusion kernel")
    root = finite_cholesky(k)
    if root is not None:
        return root
    cpu = k.cpu()
    if k.is_cuda:
        root = finite_cholesky(cpu)
        if root is not None:
            return root.to(k.device)

    # Preserve zero variance for singular kernels when an exact factor is available.
    from scipy.linalg import eigh

    try:
        values, vectors = eigh(cpu.numpy(), driver="evr")
    except np.linalg.LinAlgError:
        pass
    else:
        values = torch.from_numpy(values)
        if values.min() < -1e-10 * len(k):
            raise ValueError("RBF covariance is not positive semidefinite")
        root = torch.from_numpy(vectors) * values.clamp_min(0).sqrt()
        if root.isfinite().all():
            return root.to(k.device)

    scale = cpu.diagonal().abs().max().item()
    for multiplier in (1, 10, 100):
        jitter = multiplier * torch.finfo(cpu.dtype).eps * scale
        shifted = cpu.clone()
        shifted.diagonal().add_(jitter)
        root = finite_cholesky(shifted)
        if root is not None:
            logging.getLogger(__name__).warning("Diffusion Cholesky used diagonal jitter %.17g", jitter)
            return root.to(k.device)
    raise ValueError("No finite diffusion covariance factor within the diagonal jitter limit")


def train_step(loss, model, optimizer, step):
    if not loss.detach().isfinite():
        raise ValueError(f"Nonfinite loss at step {step}")
    optimizer.zero_grad()
    loss.backward()
    finite = [p.grad.isfinite().all() for p in model.parameters() if p.grad is not None]
    if not torch.stack(finite).all():
        raise ValueError(f"Nonfinite gradient at step {step}")
    optimizer.step()


def diffusion(z, h, sigma, rng, *, independent=False):
    with torch.no_grad():
        white = torch.randn(z.shape[1:], generator=rng, device=z.device, dtype=torch.float64)
        field = white if independent else factorize(kernel(z, h)) @ white
    return -sigma * (z.sum(0) * field.to(z.dtype)).sum(-1).mean() / 2


def losses(z, method, projection_rng, noise_rng, settings):
    alignment = (z[0] - z[1]).square().sum(-1).mean()
    reg = regularizer(z, BASE[method], projection_rng)
    noise = diffusion(z, **settings, rng=noise_rng) if settings else z.new_zeros(())
    return alignment, reg, noise
