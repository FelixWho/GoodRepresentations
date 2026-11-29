from dataclasses import replace

from hypercube.shared.model import Setting
from hypercube.shared.runner import cli


def grid():
    for geometry in ("easy", "hard"):
        base = Setting(geometry, "parity", 4.)
        yield base
        for mu in (0.02, 0.1):
            for graph in ("oracle", "knn", "random"):
                yield replace(base, graph=graph, mu=mu)
            for corruption in (0.1, 0.25, 0.5):
                yield replace(base, graph="corrupted", corruption=corruption, mu=mu)
            yield replace(base, graph="knn", distance="l2", mu=mu)


if __name__ == "__main__":
    cli("exp3_locality", grid)
