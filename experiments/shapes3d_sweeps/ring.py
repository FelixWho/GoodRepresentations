"""Six adjacent coordinate pairs, including the wraparound pair (6, 1)."""
import torch

from common.sigreg import DEFAULT_NUM_PROJECTIONS, sigreg


DIM = 6
PAIRS = tuple((i, (i + 1) % DIM) for i in range(DIM))
PAIRS_PER_UPDATE = 3
SLICES_PER_PAIR = DEFAULT_NUM_PROJECTIONS
TOTAL_SLICES = PAIRS_PER_UPDATE * SLICES_PER_PAIR


def loss(z, weight, generator):
    starts = torch.randperm(DIM, device=z.device, generator=generator)[:PAIRS_PER_UPDATE]
    coordinates = torch.stack((starts, (starts + 1) % DIM), dim=1).flatten()
    sampled = z.index_select(-1, coordinates)
    penalty = sigreg(sampled, SLICES_PER_PAIR, block_size=2, generator=generator)
    alignment = (z - z.mean(dim=0, keepdim=True)).square().mean()
    return alignment + weight * penalty
