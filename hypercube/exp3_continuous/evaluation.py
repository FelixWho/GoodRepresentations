from itertools import permutations

import torch

from hypercube.exp3_continuous.data import sample_views, terms


def r2(prediction, target):
    total = (target - target.mean(0)).square().sum(0)
    if (total == 0).any():
        raise ValueError("R² requires variation in every test factor")
    return 1 - (prediction - target).square().sum(0) / total


def probe_scores(fit_z, fit_s, test_z, test_s):
    """Select distinct coordinates on calibration data, then score frozen affine probes."""
    fit_z, fit_s, test_z, test_s = (x.double() for x in (fit_z, fit_s, test_z, test_s))
    x = fit_z - fit_z.mean(0)
    y = fit_s - fit_s.mean(0)
    query = test_z - fit_z.mean(0)
    cross = x.T @ y
    energy = x.square().sum(0)
    slopes = cross / energy.masked_fill(energy == 0, float("inf"))[:, None]
    if (y.square().sum(0) == 0).any():
        raise ValueError("Each calibration factor must vary")
    calibration_r2 = slopes * cross / y.square().sum(0)
    factors = list(range(4))
    order = list(max(permutations(factors), key=lambda p: calibration_r2[list(p), factors].sum().item()))
    single = query[:, order] * slopes[order, factors] + fit_s.mean(0)
    weights = torch.linalg.lstsq(x, y, driver="gelsd").solution
    full = query @ weights + fit_s.mean(0)
    coordinate = r2(single, test_s)
    linear = r2(full, test_s)
    return dict(coordinates_for_ABCD=[j + 1 for j in order], coordinate_r2=coordinate.tolist(),
                linear_r2=linear.tolist(), mean_coordinate_r2=coordinate.mean().item(),
                mean_linear_r2=linear.mean().item())


@torch.inference_mode()
def response_curves(model, mixing, anchors, grid):
    """Mean absolute clean response relative to setting the swept factor to zero."""
    curves = []
    for factor in range(4):
        states = anchors.repeat(len(grid), 1, 1)
        states[:, :, factor] = 0
        reference = model(terms(states[0]) @ mixing)
        states[:, :, factor] = grid[:, None]
        z = model(terms(states) @ mixing)
        curves.append((z - reference).abs().mean(dim=1))
    return torch.stack(curves)


@torch.inference_mode()
def evaluate(model, mixing, seed):
    model.eval()
    fit_s, fit_views = sample_views(mixing, 4096, torch.Generator().manual_seed(10000 + seed))
    test_s, test_views = sample_views(mixing, 4096, torch.Generator().manual_seed(20000 + seed))
    z, other = model(test_views)
    metrics = probe_scores(model(fit_views[0]), fit_s, z, test_s)
    metrics.update(alignment=(z - other).square().sum(-1).mean().item(),
                   coordinate_mean=z.mean(0).tolist(), coordinate_std=z.std(0).tolist(),
                   covariance=torch.cov(z.T).tolist(),
                   fraction_outside_cube=(z.abs() > 1).float().mean(0).tolist(),
                   mean_distance_to_endpoint=(z.abs() - 1).abs().mean(0).tolist())
    grid = torch.linspace(-1, 1, 41)
    anchors = 2 * torch.rand(64, 4, generator=torch.Generator().manual_seed(30000 + seed)) - 1
    return metrics, grid, response_curves(model, mixing, anchors, grid)
