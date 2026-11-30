import torch
from torch import nn

from hypercube.shared.model import Setting, distribution_loss, encoder


BASELINES = {
    "sigreg": Setting("easy", "sigreg", 0.08),
    "moments": Setting("easy", "moments", 4.0),
}
CONTINUOUS = ("uniform_moments", "bounded_uniform_cov")
METHODS = (*BASELINES, *CONTINUOUS)
UNIFORM_WEIGHT = 1.0
COV_WEIGHT = 4.0


def make_encoder(method):
    if method not in METHODS:
        raise ValueError(f"Unknown Experiment 3 method: {method}")
    model = encoder(4)
    if method == "bounded_uniform_cov":
        return nn.Sequential(model, nn.Tanh())
    return model


def uniform_w2(z):
    """Exact empirical-to-continuous uniform W2 squared, averaged over views and coordinates."""
    n = z.size(-2)
    midpoints = (2 * torch.arange(n, dtype=z.dtype, device=z.device) + 1) / n - 1
    residual = z.sort(dim=-2).values - midpoints[:, None]
    return residual.square().mean() + 1 / (3 * n**2)


def regularizer(z, method, rng):
    if method in BASELINES:
        return distribution_loss(z, BASELINES[method], rng)
    if method not in CONTINUOUS:
        raise ValueError(f"Unknown Experiment 3 method: {method}")
    mean = z.mean(dim=-2, keepdim=True)
    centered = z - mean
    covariance = centered.transpose(-2, -1) @ centered / z.size(-2)
    eye = torch.eye(z.size(-1), device=z.device, dtype=z.dtype)
    if method == "uniform_moments":
        penalty = mean.square().mean() + (covariance - eye / 3).square().mean()
    else:
        penalty = covariance[..., ~eye.bool()].square().mean()
    return UNIFORM_WEIGHT * uniform_w2(z) + COV_WEIGHT * penalty
