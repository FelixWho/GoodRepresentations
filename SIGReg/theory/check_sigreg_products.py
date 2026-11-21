"""Check the smooth-product counterexample and certify its quadrature constant."""

import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from objective import EppsPulley


ep = EppsPulley(1000)
A = float(ep.weights @ (ep.phi**2 * ep.t**4))
B = float(ep.weights @ (ep.phi**2 * ep.t**8 * np.cosh(ep.t**2 / 4)**2))
L8 = float(ep.weights @ (ep.phi**2 * ep.t**8))
Atilde = float(ep.weights @ (ep.phi**2 * ep.t**4 * np.cosh(ep.t**2 / 4)))

# Outward-rounded interval arithmetic verifies c > 7, the only numerical
# constant needed for the theorem's all-dimensions n <= 2d statement.
mp.iv.dps = 40
ai, bi = mp.iv.mpf(0), mp.iv.mpf(0)
for k in range(17):
    t = mp.iv.mpf(3) * k / 16
    q = mp.iv.exp(-t*t / 2)
    w = mp.iv.mpf(3) / 16 * q * (1 if k in (0, 16) else 2)
    z = t*t / 4
    ch = (mp.iv.exp(z) + mp.iv.exp(-z)) / 2
    ai += w * q*q * t**4
    bi += w * q*q * t**8 * ch*ch
c_interval = 64 * ai / bi
assert c_interval.a > 7

# Check the product-CF inequalities on sampled directions, using a stable
# expression for log(cosh) and expm1 to retain the small discrepancies.
rng = np.random.default_rng(7)
for d in (1, 8, 128, 1024):
    a = rng.normal(size=(128, d))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    s = (a**4).sum(axis=1)
    for t in ep.t[1:]:
        z = t*t * a*a / 4
        excess = np.expm1((np.log1p(np.sinh(z)**2) / 2).sum(axis=1))
        lower = t**4 * s / 32
        upper = lower * np.cosh(t*t / 4)
        assert np.all(excess >= lower * (1 - 1e-12))
        assert np.all(excess <= upper * (1 + 1e-12))

rows = []
for d, n in ((1, 2), (128, 100), (1024, 1000), (1024, 2048)):
    moment = 3 * (3*d + 32) / ((d + 2)*(d + 4)*(d + 6))
    lower, upper = L8 * moment / 1024, B * moment / 1024
    gap_upper = (n - 1) * upper - 3*A / (16*(d + 2))
    gap_lower = (n - 1) * lower - 3*Atilde / (16*(d + 2))
    assert gap_upper < 0
    assert gap_lower <= gap_upper
    rows.append(dict(d=d, n=n, R_lower=lower, R_upper=upper,
                     expected_gap_lower=gap_lower, expected_gap_upper=gap_upper,
                     sufficient_n_threshold=1 + 64*A/B*(d+4)*(d+6)/(3*d+32)))

result = dict(c_interval=str(c_interval), A=A, B=B, cases=rows,
              scope="Interval-certified constant plus numerical cross-checks; proofs in the class note.")
Path(__file__).with_name("sigreg_product_checks.json").write_text(
    json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
