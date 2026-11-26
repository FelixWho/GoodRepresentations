"""Reproduce Gaussian quadrature checks for cubic recovery compatibility.

This is an algebra check, not a trained-encoder or finite-sample experiment.
Only NumPy is required. The JSON output is written beside this script.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss


def main() -> None:
    x, w = hermegauss(80)
    w = w / np.sqrt(2 * np.pi)
    z1 = x[:, None]
    z2 = x[None, :]
    weight = w[:, None] * w[None, :]
    odd_pair = np.tanh(0.8 * z1) * np.tanh(1.3 * z2)
    hermite = {
        "111": z1**3 - 3 * z1 + np.zeros_like(z2),
        "112": (z1 * z1 - 1) * z2,
        "122": z1 * (z2 * z2 - 1),
        "222": z2**3 - 3 * z2 + np.zeros_like(z1),
    }
    odd = {key: float(np.sum(weight * odd_pair * h))
           for key, h in hermite.items()}
    nonodd = z1 * (z2 * z2 - 1)
    nonodd_mixed = float(np.sum(weight * nonodd * hermite["122"]))
    additive = 0.7 * (z1**3 - 3 * z1) - 1.2 * (z2**3 - 3 * z2)
    combined = {key: float(np.sum(weight * (odd_pair + additive) * h))
                for key, h in hermite.items()}

    assert max(abs(value) for value in odd.values()) < 1e-12
    assert abs(nonodd_mixed - 2) < 1e-12
    assert abs(combined["111"] - 4.2) < 1e-12
    assert abs(combined["222"] + 7.2) < 1e-12
    assert abs(combined["112"]) + abs(combined["122"]) < 1e-12

    result = {
        "status": "Gaussian quadrature check of exact parity identity; no trained encoder",
        "quadrature_order": 80,
        "odd_pair_third_hermite": odd,
        "nonodd_mixed_T122": nonodd_mixed,
        "odd_pair_plus_additive_cubics": combined,
    }
    output = Path(__file__).with_name("recovery_compatibility_checks.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
