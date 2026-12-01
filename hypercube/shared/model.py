from dataclasses import dataclass
from itertools import combinations, product

import torch
from torch import nn

from common.sigreg import sigreg


VERTEX_WEIGHT = 1.0


@dataclass(frozen=True)
class Setting:
    geometry: str
    method: str
    strength: float
    width: int = 4
    graph: str = "none"
    distance: str = "l1"
    mu: float = 0.0
    corruption: float = 0.0


def observations(geometry, seed):
    states = torch.tensor(list(product((-1., 1.), repeat=4)))
    rng = torch.Generator().manual_seed(seed + 100)
    basis, r = torch.linalg.qr(torch.randn(32, 10, generator=rng))
    basis = basis * r.diagonal().sign()
    alpha = {"linear": 0., "easy": 0.15, "hard": 1.0}[geometry]
    scales = torch.tensor([0.3, 0.6, 1., 1.8]) if geometry == "hard" else torch.ones(4)
    interactions = torch.stack([states[:, i] * states[:, j] for i, j in combinations(range(4), 2)], 1)
    clean = (states * scales) @ basis[:, :4].T + alpha * interactions @ basis[:, 4:].T
    return states, clean, 0.25 if geometry == "hard" else 0.1


def neighbors(kind, clean, states, corruption, seed):
    n = len(clean)
    eye = torch.eye(n, dtype=torch.bool)
    if kind == "none":
        return torch.zeros_like(eye)
    if kind == "random":
        return ~eye
    if kind == "knn":
        distances = torch.cdist(clean, clean).masked_fill(eye, float("inf"))
        return torch.zeros_like(eye).scatter_(1, distances.topk(4, largest=False).indices, True)

    oracle = (states[:, None] != states[None, :]).sum(-1) == 1
    if kind == "oracle":
        return oracle
    if kind != "corrupted":
        raise ValueError(kind)
    graph = oracle.clone()
    rng = torch.Generator().manual_seed(seed + 200)
    edges = oracle.nonzero()
    removed = edges[torch.randperm(len(edges), generator=rng)[:round(len(edges)*corruption)]]
    for i in range(n):
        targets = removed[removed[:, 0] == i, 1]
        wrong = (~(oracle[i] | eye[i])).nonzero().flatten()
        replacements = wrong[torch.randperm(len(wrong), generator=rng)[:len(targets)]]
        graph[i, targets] = False
        graph[i, replacements] = True
    return graph


def encoder(width):
    return nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, width))


def parity_loss(z):
    # Extend the existing subsets by each new coordinate, keeping the empty subset first.
    products = torch.ones_like(z[..., :1])
    for i in range(z.size(-1)):
        products = torch.cat((products, products * z[..., i:i+1]), dim=-1)
    return products[..., 1:].mean(dim=-2).square().mean()


def distribution_loss(z, setting, rng):
    if setting.method == "sigreg":
        return setting.strength * sigreg(z, 32, generator=rng)
    vertex = (z.square() - 1).square().mean()
    if setting.method == "vertex":
        return setting.strength * vertex
    if setting.method == "parity":
        penalty = parity_loss(z)
    elif setting.method == "moments":
        mean = z.mean(dim=-2, keepdim=True)
        centered = z - mean
        cov = centered.transpose(-2, -1) @ centered / z.size(-2)
        identity = torch.eye(z.size(-1), device=z.device)
        penalty = mean.square().mean() + (cov - identity).square().mean()
    else:
        raise ValueError(setting.method)
    return VERTEX_WEIGHT * vertex + setting.strength * penalty


def local_loss(z, edges, distance):
    delta = z[edges[:, 0]] - z[edges[:, 1]]
    if distance == "l1":
        return delta.abs().sum(-1).mean()
    if distance == "l2":
        return 0.5 * delta.square().sum(-1).mean()
    raise ValueError(distance)
