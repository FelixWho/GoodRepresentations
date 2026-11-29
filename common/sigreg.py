import torch
from torch import Tensor
from torch.nn import functional as F


def sigreg(z: Tensor, num_projections: int = 32, *, generator=None) -> Tensor:
    """Sliced Gaussianity loss for embeddings shaped (..., batch, features)."""
    if num_projections < 1:
        raise ValueError("num_projections must be positive")
    batch_size, width = z.shape[-2:]
    directions = torch.randn(width, num_projections, device=z.device, dtype=z.dtype,
                             generator=generator)
    projections = z @ F.normalize(directions, dim=0)

    frequencies = torch.linspace(0, 3, 17, device=z.device, dtype=z.dtype)
    target = torch.exp(-frequencies.square() / 2)
    angles = projections.unsqueeze(-1) * frequencies
    # Average over samples before comparing each projected distribution to N(0, 1).
    real_error = angles.cos().mean(dim=-3) - target
    imag_error = angles.sin().mean(dim=-3)
    error = real_error.square() + imag_error.square()
    return 2 * batch_size * torch.trapezoid(error * target, frequencies).mean()
