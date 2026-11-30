"""Shared objectives and run artifacts for the coupled-diffusion comparison."""

import json
import math
import subprocess
import warnings
from pathlib import Path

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


def provenance(method):
    from hypercube.exp3_continuous.objective import BASELINES, COV_WEIGHT, UNIFORM_WEIGHT

    name = BASE[method]
    if name == "sigreg":
        weights = dict(sigreg=BASELINES[name].strength, projections=32)
    elif name == "moments":
        weights = dict(vertex=1.0, moments=BASELINES[name].strength)
    else:
        weights = dict(uniform_w2=UNIFORM_WEIGHT, moments=COV_WEIGHT)
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return dict(base=name, weights=weights, torch=str(torch.__version__), commit=commit)


def parameters(method, pilot, domain):
    if method in ("M3", "M4"):
        if pilot is None:
            raise ValueError("Supply the reviewed Phase 0 pilot with --pilot for diffusion training")
        record = json.loads(Path(pilot).read_text())
        if record["protocol"] != "paired-rbf-v1" or record["domain"] != domain or not record["checks_passed"]:
            raise ValueError("The pilot did not pass the mechanism checks")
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


@torch.no_grad()
def factorize(k):
    chol, info = torch.linalg.cholesky_ex(k)
    if info.item() == 0:
        return chol
    # Coincident anchors can give a singular covariance. Retain its zero eigenvalues.
    try:
        values, vectors = torch.linalg.eigh(k)
    except torch.linalg.LinAlgError:
        from scipy.linalg import eigh

        warnings.warn("Retrying the diffusion kernel eigensolve with CPU LAPACK", RuntimeWarning)
        values, vectors = eigh(k.cpu().numpy(), driver="evr")
        values, vectors = torch.from_numpy(values), torch.from_numpy(vectors)
    if values.min() < -1e-10 * len(k):
        raise ValueError("RBF covariance is not positive semidefinite")
    return (vectors * values.clamp_min(0).sqrt()).to(k.device)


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
