from blockwise.shared.config import Config, method_grid
from blockwise.shared.runner import cli


def grid():
    yield from method_grid(Config("cifar100", seconds=3600), ("full", "block", "block_cov", "moments"))


if __name__ == "__main__":
    cli("exp2_cifar", grid)
