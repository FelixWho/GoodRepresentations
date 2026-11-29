import torch
from torch import Tensor

from common.sigreg import sigreg


def cross_block_covariance(z: Tensor, block_size: int) -> Tensor:
    """Mean squared sample covariance between coordinates in different blocks."""
    width = z.size(-1)
    if width == block_size:
        return z.new_zeros(())
    centered = z - z.mean(dim=-2, keepdim=True)
    covariance = centered.transpose(-1, -2) @ centered / (z.size(-2) - 1)
    block_ids = torch.arange(width, device=z.device) // block_size
    different_blocks = block_ids[:, None] != block_ids[None, :]
    return covariance[..., different_blocks].square().mean()


def blockwise_loss(
    z: Tensor,
    block_size: int,
    *,
    num_projections: int = 32,
    sigreg_weight: float = 0.05,
    covariance_weight: float = 0.0,
) -> Tensor:
    """LeJEPA loss for (views, batch, features), with SIGReg applied per block."""
    if z.ndim != 3 or z.size(0) < 2 or z.size(1) < 2:
        raise ValueError("expected at least two views and two samples per batch")
    if block_size < 1 or z.size(-1) == 0 or z.size(-1) % block_size:
        raise ValueError("block_size must be positive and divide the embedding width")
    if not 0 <= sigreg_weight <= 1 or covariance_weight < 0:
        raise ValueError("sigreg_weight must be in [0, 1] and covariance_weight nonnegative")

    alignment = (z - z.mean(dim=0, keepdim=True)).square().mean()
    block_losses = [sigreg(block, num_projections) for block in z.split(block_size, dim=-1)]
    gaussianity = torch.stack(block_losses).mean()
    loss = (1 - sigreg_weight) * alignment + sigreg_weight * gaussianity
    if covariance_weight:
        loss = loss + covariance_weight * cross_block_covariance(z, block_size)
    return loss
