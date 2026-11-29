from hypercube.shared.model import Setting
from hypercube.shared.runner import cli


def grid():
    for method in ("parity", "moments", "sigreg"):
        for strength in ((0.02, 0.08) if method == "sigreg" else (1., 4.)):
            yield Setting("easy", method, strength)


if __name__ == "__main__":
    cli("exp2_factorization", grid)
