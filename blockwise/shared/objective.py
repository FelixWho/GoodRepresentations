import torch

from blockwise.loss import cross_block_covariance
from common.sigreg import full_sigreg_terms, sigreg


def objective(z, cfg, generator=None):
    """Alignment plus the weighted regularizer; z has shape (views, batch, width)."""
    if cfg.method == "sigreg":
        alignment, penalty = full_sigreg_terms(z, cfg.projections, generator)
        return alignment + cfg.weight * penalty, alignment
    alignment = (z - z.mean(dim=0, keepdim=True)).square().mean()
    if cfg.method == "moments":
        mean = z.mean(dim=1, keepdim=True)
        centered = z - mean
        cov = centered.transpose(1, 2) @ centered / (z.size(1) - 1)
        identity = torch.eye(z.size(-1), device=z.device, dtype=z.dtype)
        penalty = cfg.mean_weight * mean.square().mean()
        penalty = penalty + cfg.covariance_weight * (cov - identity).square().mean()
    else:
        width = z.size(-1) if cfg.method == "full" else cfg.block
        per_block = cfg.projections // (z.size(-1) // width)
        penalty = cfg.weight * sigreg(z, per_block, block_size=width, generator=generator)
        if cfg.method == "block_cov" and cfg.mu:
            penalty = penalty + cfg.mu * cross_block_covariance(z, cfg.block)
    return alignment + penalty, alignment
