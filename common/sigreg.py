from functools import cache

import torch
from torch import Tensor
from torch.nn import functional as F


DEFAULT_NUM_PROJECTIONS = 256


@cache
@torch.inference_mode(False)
def _quadrature(device, dtype):
    """Fixed SIGReg grid and doubled trapezoid weights from LeJEPA's MINIMAL.md."""
    t = torch.linspace(0, 3, 17, device=device, dtype=dtype)
    phi = torch.exp(-t.square() / 2)
    dt = 3 / (t.numel() - 1)
    weights = torch.full_like(t, 2 * dt)
    weights[[0, -1]] = dt
    return t, phi, weights * phi


def sigreg(
    z: Tensor, num_projections: int = DEFAULT_NUM_PROJECTIONS, *, block_size=None, generator=None
) -> Tensor:
    """Sliced Gaussianity for (..., batch, features), using num_projections per block."""
    if num_projections < 1:
        raise ValueError("num_projections must be positive")
    if z.dtype in (torch.float16, torch.bfloat16):
        z = z.float()
    batch_size, width = z.shape[-2:]
    rng = dict(device=z.device, dtype=z.dtype, generator=generator)
    if block_size is None or block_size == width:
        directions = torch.randn(width, num_projections, **rng)
        projections = z @ F.normalize(directions, dim=0)
    else:
        if block_size < 1 or width % block_size:
            raise ValueError("block_size must be positive and divide the embedding width")
        blocks = width // block_size
        directions = torch.randn(blocks, block_size, num_projections, **rng)
        # Project all blocks in one batched matmul; each block shares its directions across views.
        samples = z.reshape(-1, blocks, block_size).transpose(0, 1)
        projected = torch.bmm(samples, F.normalize(directions, dim=1))
        projections = projected.reshape(blocks, *z.shape[:-1], num_projections)

    t, phi, weights = _quadrature(z.device, z.dtype)
    angles = projections.unsqueeze(-1) * t
    error = (angles.cos().mean(-3) - phi).square() + angles.sin().mean(-3).square()
    return ((error @ weights) * batch_size).mean()


def full_sigreg_terms(z, projections, generator):
    """Return unweighted centroid alignment and full-vector SIGReg for two views."""
    penalty = sigreg(z, projections, generator=generator)
    alignment = (z - z.mean(dim=0, keepdim=True)).square().mean()
    return alignment, penalty
