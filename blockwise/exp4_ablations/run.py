from dataclasses import replace

from blockwise.shared.config import Config, SIGREG_WEIGHTS, method_grid
from blockwise.shared.runner import cli


def grid():
    for dataset in ("laplace", "cifar100"):
        base = Config(dataset, seconds=60 if dataset == "laplace" else 3600)
        yield from method_grid(base, ("full", "block", "block_cov", "moments"))
        for weight in SIGREG_WEIGHTS:
            for block in (4, 16, 32, 64, 128):
                yield replace(base, method="block", block=block, weight=weight)
            for mu in (0.1, 0.3, 3.0):
                yield replace(base, method="block_cov", weight=weight, mu=mu)


if __name__ == "__main__":
    cli("exp4_ablations", grid)
