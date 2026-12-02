"""Gaussian radius, joint block-energy fractions and within-block moments."""
import math

import torch
from torch.nn import functional as F


def helmert(blocks, device, dtype):
    j = torch.arange(1, blocks, device=device, dtype=dtype)[:, None]
    i = torch.arange(blocks, device=device)
    return ((i < j).to(dtype) - j * (i == j)) / (j * (j + 1)).sqrt()


def regularizer(z, block_size, directions, reference_rng):
    z = z.float()
    views, n, dim = z.shape
    blocks = dim // block_size
    x = z.reshape(views, n, blocks, block_size)
    g = torch.randn(n, blocks, block_size, generator=reference_rng, device=z.device, dtype=z.dtype)
    energies, ref_energies = x.square().sum(-1), g.square().sum(-1)
    total, ref_total = energies.sum(-1), ref_energies.sum(-1)
    # Subtracting the same target mean from both sets of sorted radii cancels.
    radius = (total.sort(dim=1).values - ref_total.sort().values).square().mean() / (2 * dim)

    fractions = energies / total.unsqueeze(-1).clamp_min(1e-12)
    ref_fractions = ref_energies / ref_total.unsqueeze(-1).clamp_min(1e-12)
    basis = helmert(blocks, z.device, z.dtype)
    axes = torch.randn(blocks - 1, directions, generator=reference_rng, device=z.device, dtype=z.dtype)
    projection = math.sqrt(blocks * (dim / 2 + 1)) * (basis.T @ F.normalize(axes, dim=0))
    actual = (fractions - 1 / blocks) @ projection
    reference = (ref_fractions - 1 / blocks) @ projection
    allocation = (actual.sort(dim=1).values - reference.sort(dim=0).values).square().mean()

    mean = x.mean(dim=1)
    centered = x - mean.unsqueeze(1)
    cov = torch.einsum("vnbi,vnbj->vbij", centered, centered) / n
    diagonal = cov.diagonal(dim1=-2, dim2=-1)
    off_diagonal = cov - torch.diag_embed(diagonal)
    moments = (mean.square().mean() + (diagonal - 1).square().mean()
               + (off_diagonal.square().sum(dim=(-1, -2)) / (block_size * (block_size - 1))).mean())
    return radius + allocation + moments
