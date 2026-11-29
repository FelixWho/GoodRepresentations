import math

import torch
from torch.nn.functional import normalize

from blockwise.loss import cross_block_covariance


def gaussian_errors(z, size, projections, rng):
    """Mean block errors. MMD² uses the nonnegative, biased empirical estimator."""
    n = len(z)
    errors = []
    for block in z.split(size, dim=1):
        reference = torch.randn(n, size, generator=rng)
        directions = normalize(torch.randn(size, projections, generator=rng), dim=0)
        # Normal quantile midpoints provide a deterministic 1D target.
        quantiles = torch.special.ndtri((torch.arange(n) + 0.5) / n)
        ordered = (block @ directions).sort(dim=0).values
        sw2 = (ordered - quantiles[:, None]).square().mean().sqrt()

        xx = torch.cdist(block, block).square()
        yy = torch.cdist(reference, reference).square()
        xy = torch.cdist(block, reference).square()
        row = {"sw2": sw2.item()}
        for multiplier in (0.5, 1.0, 2.0):
            scale = 2 * size * multiplier ** 2
            mmd2 = ((-xx / scale).exp().mean() + (-yy / scale).exp().mean()
                    - 2 * (-xy / scale).exp().mean())
            row[f"mmd2_{multiplier:g}"] = mmd2.item()

        covariance = torch.cov(block.T).reshape(size, size)
        row["cov_error"] = ((covariance - torch.eye(size)).norm() / math.sqrt(size)).item()
        errors.append(row)
    return {name: sum(row[name] for row in errors) / len(errors) for name in errors[0]}


def contract_metrics(z, cfg, seed):
    z = z.detach().float().cpu()
    rng = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(z.shape, generator=rng)
    cov = torch.cov(z.T)
    eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0)
    rank = 0.0
    if eigenvalues.sum() > 0:
        probabilities = eigenvalues[eigenvalues > 0] / eigenvalues.sum()
        rank = (-torch.sum(probabilities * probabilities.log())).exp().item()

    metrics = {"effective_rank": rank}
    sizes = {8}
    if cfg.method in ("block", "block_cov"):
        sizes.add(cfg.block)
    for size in sorted(sizes):
        metrics[f"cross_cov_b{size}"] = cross_block_covariance(z, size).item()
        for prefix, samples in (("", z), ("floor_", gaussian)):
            paired_rng = torch.Generator().manual_seed(seed + size)
            row = gaussian_errors(samples, size, cfg.eval_projections, paired_rng)
            metrics.update({f"{prefix}{key}_b{size}": value for key, value in row.items()})
    return metrics, cov
