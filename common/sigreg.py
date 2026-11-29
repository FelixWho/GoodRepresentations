import torch
from torch import Tensor
from torch.nn import functional as F


def sigreg(z: Tensor, num_projections: int = 32, *, block_size=None, generator=None) -> Tensor:
    """Sliced Gaussianity for (..., batch, features), using num_projections per block."""
    if num_projections < 1:
        raise ValueError("num_projections must be positive")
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

    frequencies = torch.linspace(0, 3, 17, device=z.device, dtype=z.dtype)
    target = torch.exp(-frequencies.square() / 2)
    angles = projections.unsqueeze(-1) * frequencies
    # Average over samples before comparing each projected distribution to N(0, 1).
    real_error = angles.cos().mean(dim=-3) - target
    imag_error = angles.sin().mean(dim=-3)
    error = real_error.square() + imag_error.square()
    return 2 * batch_size * torch.trapezoid(error * target, frequencies).mean()
