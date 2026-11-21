"""DSReg on frozen image representations using the pinned upstream optimizer.

Only frozen representations and observed images enter ``fit_from_images``.
The adapter separates the anchor subset from the full nearest-neighbor pool;
upstream ``fit_dsreg`` instead uses every supplied row as an anchor. The local
ridge formula and the orthogonal optimization objective are the upstream ones.
No encoder training, latent labels, or analytical decoder derivatives occur here.
"""

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
import time

import torch


_VENDOR = Path(__file__).resolve().parent / "vendor" / "dsreg"
_PIN = "b7cecd114f74d5f173fdf3e37ef411be65a887d0"


@lru_cache(maxsize=1)
def _upstream():
    """Load the vendored package without accepting a different installed DSReg."""
    name = "_compositional_mvp_official_dsreg"
    spec = importlib.util.spec_from_file_location(
        name, _VENDOR / "dsreg" / "__init__.py",
        submodule_search_locations=[str(_VENDOR / "dsreg")],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Pinned DSReg source is missing at {_VENDOR}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class DSRegFit:
    """A frozen affine map; row samples transform as ``h @ weight + bias``."""

    rotation: torch.Tensor
    mean: torch.Tensor
    whitening: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor
    info: dict

    def transform(self, h):
        values = torch.as_tensor(h, dtype=self.weight.dtype, device="cpu").detach()
        return values @ self.weight + self.bias

    def state_dict(self):
        return {
            "rotation": self.rotation,
            "mean": self.mean,
            "whitening": self.whitening,
            "weight": self.weight,
            "bias": self.bias,
            "info": self.info,
        }


def _local_jacobians(h, x, anchors, *, k, ridge, chunk_size):
    """The upstream local ridge estimator, with an explicit anchor subset.

    B_i = (delta_x.T delta_h) (delta_h.T delta_h + ridge I)^(-1).
    Every anchor is excluded from its own neighbor set. All rows remain in the
    neighbor pool. The returned tensor has shape (anchors, pixels, h_dim).
    """
    n, dimension = h.shape
    eye = torch.eye(dimension, dtype=h.dtype)
    pieces = []
    for start in range(0, len(anchors), chunk_size):
        indices = anchors[start:start + chunk_size]
        anchor_h, anchor_x = h[indices], x[indices]
        distances = torch.cdist(anchor_h, h)
        distances[torch.arange(len(indices)), indices] = float("inf")
        neighbors = torch.topk(distances, k=k, largest=False).indices
        dh = h[neighbors] - anchor_h[:, None, :]
        dx = x[neighbors] - anchor_x[:, None, :]
        gram = torch.einsum("bki,bkj->bij", dh, dh)
        cross = torch.einsum("bki,bkj->bij", dx, dh)
        coef_t = torch.linalg.solve(
            gram + ridge * eye.expand(len(indices), dimension, dimension),
            cross.transpose(-1, -2),
        )
        pieces.append(coef_t.transpose(-1, -2))
    return torch.cat(pieces, dim=0)


def fit_from_images(
    h, x, seed=0, *, n_anchors=256, k=128, ridge=1e-3,
    steps=1000, lr=1e-2, restarts=8, whiten_input=True, whitening_eps=1e-6,
    max_pixels=None, chunk_size=64, num_threads=1,
):
    """Fit a frozen DSReg rotation from representations and training images.

    ``h`` has shape (n, d); ``x`` has shape (n, ...) and is flattened without
    per-pixel normalization. ``d`` is the caller's estimated representation
    dimension, never a latent-label count. All n rows form the neighbor pool;
    anchors are sampled uniformly with the supplied seed. Optional pixel
    subsampling is also uniform and independent of image values or labels.

    The default applies upstream symmetric training-covariance whitening.
    Use ``whiten_input=False`` for an already whitened frozen representation;
    the returned affine map then expects inputs in that whitened space.
    Rotation uses unmodified upstream ``optimize_rotation`` and ``l1_criterion``.
    The result's orientation is ``((h - mean) @ whitening) @ rotation.T``.
    """
    started = time.perf_counter()
    dtype = torch.get_default_dtype()
    h = torch.as_tensor(h, dtype=dtype, device="cpu").detach()
    x = torch.as_tensor(x, dtype=dtype, device="cpu").detach()
    if h.ndim != 2 or x.ndim < 2 or len(h) != len(x):
        raise ValueError("Expected h of shape (n, d) and x of shape (n, ...).")
    n, dimension = h.shape
    if n <= dimension or dimension < 1:
        raise ValueError("Need more samples than representation dimensions.")
    if not (dimension < k < n):
        raise ValueError("Need representation dimension < k < sample count.")
    if not (1 <= n_anchors <= n) or chunk_size < 1:
        raise ValueError("Need 1 <= n_anchors <= sample count and chunk_size >= 1.")
    if ridge <= 0 or steps < 1 or restarts < 1 or lr <= 0 or num_threads < 1:
        raise ValueError("ridge, steps, restarts, lr, and num_threads must be positive.")
    x = x.reshape(n, -1)
    if not bool(torch.isfinite(h).all()) or not bool(torch.isfinite(x).all()):
        raise ValueError("Representations and images must contain finite values.")
    observed_pixels = x.shape[1]
    if max_pixels is not None and max_pixels < 1:
        raise ValueError("max_pixels must be positive when supplied.")

    upstream = _upstream()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    anchors = torch.randperm(n, generator=generator)[:n_anchors]
    pixels = None
    if max_pixels is not None and max_pixels < observed_pixels:
        pixels = torch.randperm(observed_pixels, generator=generator)[:max_pixels]
        x = x[:, pixels]

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(num_threads)
        covariance = torch.cov(h.T) if dimension > 1 else h.var().reshape(1, 1)
        covariance_eigenvalues = torch.linalg.eigvalsh(covariance.double()).tolist()
        if whiten_input:
            h_white, mean, whitening = upstream.whiten(h, eps=whitening_eps)
        else:
            h_white, mean, whitening = h, torch.zeros(dimension, dtype=dtype), torch.eye(dimension, dtype=dtype)
        jacobian_started = time.perf_counter()
        jacobians = _local_jacobians(
            h_white, x, anchors, k=k, ridge=ridge, chunk_size=chunk_size,
        )
        jacobian_seconds = time.perf_counter() - jacobian_started
        identity = torch.eye(dimension, dtype=dtype)
        before = upstream.l1_criterion(jacobians, identity).item()
        rotation_started = time.perf_counter()
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            torch.manual_seed(int(seed) + 100003)
            rotation, after = upstream.optimize_rotation(
                jacobians, steps=steps, lr=lr, restarts=restarts,
            )
        rotation_seconds = time.perf_counter() - rotation_started
    finally:
        torch.set_num_threads(previous_threads)

    rotation = rotation.detach()
    mean, whitening = mean.detach(), whitening.detach()
    weight = whitening @ rotation.T
    bias = -mean @ weight
    info = {
        "backend": "official_dsreg.optimize_rotation",
        "repository": "https://github.com/kunwuz/dsreg",
        "commit": _PIN,
        "upstream_version": upstream.__version__,
        "jacobian_estimator": "upstream_local_ridge_formula_with_separate_anchor_subset",
        "oracle_jacobians_used": False,
        "latent_labels_used": False,
        "encoder_updated": False,
        "whiten_input": bool(whiten_input),
        "whitening_epsilon": float(whitening_eps),
        "input_covariance_eigenvalues": covariance_eigenvalues,
        "n_neighbor_pool": n,
        "n_anchors": int(n_anchors),
        "anchor_indices": anchors.tolist(),
        "k": int(k),
        "representation_dimension": dimension,
        "raw_observation_dimensions": observed_pixels,
        "used_observation_dimensions": x.shape[1],
        "pixel_indices": None if pixels is None else pixels.tolist(),
        "pixel_selection": "all" if pixels is None else "uniform_data_independent",
        "ridge": float(ridge),
        "steps": int(steps),
        "lr": float(lr),
        "restarts": int(restarts),
        "seed": int(seed),
        "num_threads": int(num_threads),
        "criterion_before": before,
        "criterion_after": after,
        "orthogonality_max_abs_error": float((rotation @ rotation.T - identity).abs().max()),
        "jacobian_seconds": jacobian_seconds,
        "rotation_seconds": rotation_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "transform_orientation": "((h - mean) @ whitening) @ rotation.T = h @ weight + bias",
    }
    return DSRegFit(rotation, mean, whitening, weight, bias, info)
