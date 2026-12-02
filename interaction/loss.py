"""Orthogonality of coordinates and their square-free pair products."""
from itertools import combinations

import torch

from common.coordinate_groups import choose_groups


LEFT, RIGHT = zip(*combinations(range(4), 2))


def regularizer(z, group_count, subset_rng):
    groups = choose_groups(z.size(-1), 4, group_count, subset_rng)
    x = z.float()[..., groups].transpose(1, 2)  # views, groups, samples, coordinates
    features = torch.cat((x, x[..., LEFT] * x[..., RIGHT]), dim=-1)
    means = features.mean(dim=-2)
    second = features.transpose(-1, -2) @ features / z.size(1)
    diagonal = second.diagonal(dim1=-2, dim2=-1)
    off_diagonal = second - torch.diag_embed(diagonal)
    return (means.square().mean() + (diagonal - 1).square().mean()
            + (off_diagonal.square().sum(dim=(-1, -2)) / 90).mean())
