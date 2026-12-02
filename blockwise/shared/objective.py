import torch

from blockwise.loss import cross_block_covariance
from common.sigreg import full_sigreg_terms, sigreg


def blockwise_sigreg_terms(z, block_size, projections_per_block, generator):
    """Unweighted centroid alignment and SIGReg averaged over the coordinate blocks."""
    alignment = (z - z.mean(dim=0, keepdim=True)).square().mean()
    penalty = sigreg(z, projections_per_block, block_size=block_size, generator=generator)
    return alignment, penalty


def objective(z, cfg, generator=None):
    """Alignment plus the weighted regularizer; z has shape (views, batch, width)."""
    if cfg.method == "sigreg":
        alignment, penalty = full_sigreg_terms(z, cfg.projections, generator)
        return alignment + cfg.weight * penalty, alignment
    if cfg.method == "moments":
        alignment = (z - z.mean(dim=0, keepdim=True)).square().mean()
        mean = z.mean(dim=1, keepdim=True)
        centered = z - mean
        cov = centered.transpose(1, 2) @ centered / (z.size(1) - 1)
        identity = torch.eye(z.size(-1), device=z.device, dtype=z.dtype)
        penalty = cfg.mean_weight * mean.square().mean()
        penalty = penalty + cfg.covariance_weight * (cov - identity).square().mean()
    else:
        width = z.size(-1) if cfg.method == "full" else cfg.block
        per_block = cfg.projections // (z.size(-1) // width)
        alignment, reg = blockwise_sigreg_terms(z, width, per_block, generator)
        penalty = cfg.weight * reg
        if cfg.method == "block_cov" and cfg.mu:
            penalty = penalty + cfg.mu * cross_block_covariance(z, cfg.block)
    return alignment + penalty, alignment
