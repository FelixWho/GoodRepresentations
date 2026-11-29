from dataclasses import replace

from blockwise.shared.config import Config, method_grid
from blockwise.shared.runner import cli


def grid():
    for dim in (16, 32, 64, 128):
        yield from method_grid(replace(Config("laplace"), dim=dim), ("full", "block"))


if __name__ == "__main__":
    cli("exp1_contract", grid)
