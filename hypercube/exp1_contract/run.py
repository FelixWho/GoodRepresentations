from hypercube.shared.model import Setting
from hypercube.shared.runner import cli


def grid():
    for method in ("vertex", "moments", "parity"):
        for strength in (1., 4.):
            yield Setting("linear", method, strength)
        yield Setting("linear", method, 4., width=2)


if __name__ == "__main__":
    cli("exp1_contract", grid)
