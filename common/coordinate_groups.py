"""Uniform unordered coordinate groups, without replacement within each step."""
from itertools import combinations
from math import comb

import torch


def choose_groups(dim, width, count, generator):
    if not 1 <= width <= dim or not 1 <= count <= comb(dim, width):
        raise ValueError("Invalid coordinate group size or count")
    if count == comb(dim, width):
        return list(combinations(range(dim), width))
    groups = set()
    while len(groups) < count:
        indices = torch.randperm(dim, generator=generator)[:width].tolist()
        groups.add(tuple(sorted(indices)))
    return sorted(groups)
