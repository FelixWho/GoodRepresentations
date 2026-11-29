import torch

from blockwise.loss import cross_block_covariance
from common.sigreg import sigreg


def objective(z, cfg, generator=None):
    """Alignment plus the weighted regularizer; z has shape (views, batch, width)."""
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
        blocks = z.split(width, dim=-1)
        per_block = cfg.projections // len(blocks)
        losses = [sigreg(block, per_block, generator=generator) for block in blocks]
        penalty = cfg.weight * torch.stack(losses).mean()
        if cfg.method == "block_cov" and cfg.mu:
            penalty = penalty + cfg.mu * cross_block_covariance(z, cfg.block)
    return alignment + penalty, alignment
