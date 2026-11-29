import math

import torch
from torch import nn

from blockwise.exp1_contract.metrics import contract_metrics


class LaplaceTask:
    def __init__(self, cfg):
        self.cfg = cfg
        matrix_rng = torch.Generator().manual_seed(cfg.split_seed)
        q, r = torch.linalg.qr(torch.randn(128, 128, generator=matrix_rng))
        self.mixing = (q * r.diag().sign() * torch.linspace(0.5, 2, 128)).T
        self.encoder = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, cfg.dim))
        self.steps_per_epoch = None

    def views(self, n, rng):
        # The difference of two independent Exp(1) samples is Laplace(0, 1).
        first = torch.empty(n, 128).exponential_(generator=rng)
        second = torch.empty_like(first).exponential_(generator=rng)
        x = ((first - second) / math.sqrt(2)) @ self.mixing
        return [x + 0.1 * torch.randn(x.shape, generator=rng) for _ in range(2)]

    def batches(self):
        rng = torch.Generator().manual_seed(self.cfg.seed + 1000)
        while True:
            yield self.views(self.cfg.batch_size, rng)

    @torch.no_grad()
    def evaluate(self, split, detailed):
        cfg = self.cfg
        seed = cfg.split_seed + (10000 if split == "validation" else 20000)
        views = self.views(cfg.eval_samples, torch.Generator().manual_seed(seed))
        z = torch.stack([self.encoder(view.to(cfg.device)).cpu() for view in views])
        metrics, covariance = contract_metrics(z[0], cfg, seed + 1)
        metrics["heldout_alignment"] = (z - z.mean(dim=0)).square().mean().item()
        return metrics, covariance
