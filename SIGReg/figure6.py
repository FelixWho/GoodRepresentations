"""LeJEPA Fig. 6 experiment, using the lower-dimensional setting from Fig. 16.

Matches figures/nonparametric_example.py: N=100, D=128, M=10, Adam lr=0.1,
1520 steps, seed=0, X offset=1. Use --d 1024 for the main Figure 6 setting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


METHODS = ("VCReg", "ExtendedJarqueBera", "CramerVonMises", "Watson",
           "AndersonDarling", "EppsPulley")
SOURCE = ("https://github.com/galilai-group/lejepa/blob/"
          "c293d291ca87cd4fddee9d3fffe4e914c7272052/figures/nonparametric_example.py")


def log_normal_cdf(x):
    """The upstream Anderson-Darling tail approximation (threshold 3)."""
    result = torch.empty_like(x)
    middle = x.abs() <= 3
    result[middle] = ((1 + torch.erf(x[middle] / 2**0.5)) / 2).log()
    for mask, left in ((x < -3, True), (x > 3, False)):
        tail = x[mask].abs()
        denominator = (0.656 * tail + 0.344 * tail.square() + 5.334).sqrt()
        if left:
            result[mask] = -(tail.square() + np.log(2 * np.pi)) / 2 - denominator.log()
        else:
            result[mask] = torch.log1p(-(-tail.square() / 2).exp()
                                     / np.sqrt(2 * np.pi) / denominator)
    return result


class GaussianTest(torch.nn.Module):
    """One statistic per column of an (N, M) tensor; target is N(0, 1)."""

    def __init__(self, name, n):
        super().__init__()
        if name not in METHODS:
            raise ValueError(name)
        self.name = name
        self.register_buffer("rank", torch.arange(1, n + 1, dtype=torch.float64)[:, None])
        t = torch.linspace(0, 3, 17)
        phi = torch.exp(-t.square() / 2)
        weights = torch.full_like(t, 2 * 3 / 16)
        weights[[0, -1]] = 3 / 16
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, x):
        n = x.shape[0]
        if self.name == "EppsPulley":
            phase = x[..., None] * self.t
            error = (phase.cos().mean(0) - self.phi).square() + phase.sin().mean(0).square()
            return n * (error @ self.weights)
        if self.name in ("VCReg", "ExtendedJarqueBera"):
            mean = x.mean(0)
            var = x.var(0)
            score = mean.square() / (var / n) + (var - 1).square() / (2 / (n - 1))
            if self.name == "ExtendedJarqueBera":
                standardized = (x - mean) / var.sqrt().clamp_min(1e-8)
                score = score + n / 6 * (standardized.pow(3).mean(0).square()
                                        + 0.25 * (standardized.pow(4).mean(0) - 3).square())
            return score
        ordered = x.sort(dim=0).values
        cdf = (1 + torch.erf(ordered / 2**0.5)) / 2
        # Upstream uses the mean squared CDF error, without the classical constant.
        cvm = (cdf - (self.rank - 0.5) / n).square().mean(0)
        if self.name == "CramerVonMises":
            return cvm
        if self.name == "Watson":
            mean_cdf = ((1 + torch.erf(x / 2**0.5)) / 2).mean(0)
            return cvm - (mean_cdf - 0.5).square()
        logs = log_normal_cdf(ordered) + log_normal_cdf(-ordered.flip(0))
        return -n - torch.tensordot(logs, (2 * self.rank[:, 0] - 1), dims=([0], [0])) / n


def x_samples(n, d, seed, shift=1.0):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=rng)
    signs = (torch.rand(n, generator=rng) > 0.5).float() * 2 - 1
    x[:, 1] = signs * x[:, 0]
    x[:, :2] += shift
    return x


def directions(d, m, rng, reference):
    a = torch.randn(d, m, generator=rng, device=reference.device, dtype=reference.dtype)
    return a / a.norm(dim=0)


def optimize(initial, name, steps, slices, lr, seed):
    x = initial.clone().requires_grad_()
    test = GaussianTest(name, len(x)).to(x)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    optimizer = torch.optim.Adam([x], lr=lr)
    for step in range(steps):
        # The official slicing module seeds each projection draw by its global step.
        rng.manual_seed(seed + step)
        a = directions(x.shape[1], slices, rng, x)
        optimizer.zero_grad(set_to_none=True)
        loss = test(x @ a).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name}: nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
    return x.detach()


@torch.no_grad()
def diagnostics(x, a):
    test = GaussianTest("EppsPulley", len(x)).to(x)
    # Gaussian-kernel MMD against the exact N(0, I_2), using the original plane.
    xy = x[:, :2].double()
    kernel = torch.exp(-torch.cdist(xy, xy).square() / 2)
    mmd = kernel.mean() - torch.exp(-xy.square().sum(1) / 4).mean() + 1 / 3
    return {"sliced_ep": test(x @ a).mean().item(), "plane_mmd2": mmd.item()}


def plot(samples, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(samples), figsize=(16, 5.4), sharex="row", sharey="row",
                             layout="constrained")
    fig.set_constrained_layout_pads(h_pad=0.08, w_pad=0.03, hspace=0.05, wspace=0.04)
    for column, (name, x) in enumerate(samples.items()):
        for row, start in enumerate((0, 2)):
            ax = axes[row, column]
            ax.scatter(x[:, start], x[:, start + 1], s=18, alpha=0.6,
                       color="0.5" if column == 0 else "forestgreen",
                       edgecolors="0.25", linewidths=0.4)
            ax.set(xlim=(-4, 5), ylim=(-4, 5), aspect="equal",
                   xlabel=f"dim {start + 1}")
            if column == 0:
                ax.set_ylabel(f"dim {start + 2}")
            if row == 0:
                ax.set_title(name, fontsize=10)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--slices", type=int, default=10)
    parser.add_argument("--steps", type=int, default=1520)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shift", type=float, default=1.0,
                        help="X center, following the plotted offset; use 0 for standard marginals")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.n < 4 or args.d < 4 or args.slices < 1 or args.steps < 1 or args.lr <= 0:
        parser.error("Require n >= 4, d >= 4, slices >= 1, steps >= 1, lr > 0.")
    if args.output is None:
        args.output = Path(__file__).parent / f"results/local/figure6_paper_d{args.d}_n{args.n}"
    torch.set_num_threads(1)
    initial = x_samples(args.n, args.d, args.seed, args.shift).to(args.device)
    eval_rng = torch.Generator(device=initial.device).manual_seed(args.seed + 2)
    a = directions(args.d, 2048, eval_rng, initial)
    samples = {"Original": initial.cpu().numpy()}
    metrics = {"Original": diagnostics(initial, a)}
    for name in METHODS:
        x = optimize(initial, name, args.steps, args.slices, args.lr, args.seed)
        samples[name] = x.cpu().numpy()
        metrics[name] = diagnostics(x, a)
        print(f"{name}: {metrics[name]}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "samples.npz", **samples)
    config = vars(args) | {"output": str(args.output)}
    (args.output / "metrics.json").write_text(json.dumps(
        {"source": SOURCE, "config": config, "metrics": metrics}, indent=2) + "\n")
    plot(samples, args.output / "figure6.png")
    print(args.output / "figure6.png")


if __name__ == "__main__":
    main()
