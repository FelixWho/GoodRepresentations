
import numpy as np
from scipy.optimize import minimize

# Experiment settings
d, r = 4096, 2048
N = 256                       # Batch size
lam = 0.05                    # LeJEPA regularization weight
beta = lam / (1 - lam)

rho_good, rho_bad = 0.6, 0.2
c_good = (1 - rho_good) / 2
c_bad = (1 - rho_bad) / 2
alpha = r / d

# Epps-Pulley quadrature: same 17 knots as LeJEPA
t = np.linspace(0, 3, 17)
dt = t[1] - t[0]
weights = np.full(17, 2 * dt)
weights[[0, -1]] = dt

phi = np.exp(-t**2 / 2)
weights *= phi

def ep_loss(v):
    """Expected finite-N Epps-Pulley statistic for N(0,v)."""
    v = np.asarray(v)
    cf = np.exp(-v[..., None] * t**2 / 2)
    return np.sum(
        weights * (N * (cf - phi)**2 + 1 - cf**2),
        axis=-1
    )

# For a random unit slice, the fraction of squared
# direction length in the first r dimensions follows Beta.
rng = np.random.default_rng(0)
p0 = rng.beta(r / 2, (d - r) / 2, size=4096)
p = np.concatenate([p0, 1 - p0])  # Variance reduction

def objective(s, method):
    s_good, s_bad = s

    # Expected LeJEPA two-view alignment loss
    alignment = (
        alpha * c_good * s_good
        + (1 - alpha) * c_bad * s_bad
    )

    if method == "random":
        # Variance along a uniformly random direction
        v = p * s_good + (1 - p) * s_bad
        regularizer = ep_loss(v).mean()
    else:
        # Same statistic, but along covariance eigenvectors
        regularizer = (
            alpha * ep_loss(s_good)
            + (1 - alpha) * ep_loss(s_bad)
        )

    return alignment + beta * regularizer

# Optimize the two encoder variances
results = {}
print("Metrics: variances are squared encoder gains for unit-variance inputs (1 = orthogonal baseline); "
      "near 0 means suppression. Participation ratio counts effective covariance directions. "
      "J = view-to-view MSE/4 + beta * batch-scaled Epps-Pulley statistic; lower J is better "
      "for this loss, not necessarily for retention. See SIGReg/docs/METRICS.md.")

for method in ["random", "spectral"]:
    result = minimize(
        objective,
        x0=[1.0, 1.0],
        args=(method,),
        method="L-BFGS-B",
        bounds=[(0, None), (0, None)],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    assert result.success, result.message
    results[method] = result.x

    sg, sb = result.x
    effective_rank = (
        (r * sg + (d-r) * sb)**2
        / (r * sg**2 + (d-r) * sb**2)
    )

    print(f"\n{method.upper()}")
    print(f"Stronger-factor variance (s_g): {sg:.4f}")
    print(f"Weaker-factor variance (s_b):   {sb:.4f}")
    print(f"Participation ratio:           {effective_rank:.1f} / {d}")
    print(f"Full expected objective J:     {result.fun:.5f}")

# Compare each learned encoder under both objectives
print("\nCross-evaluation:")
for method, s in results.items():
    print(
        f"{method:8s} encoder | "
        f"J_random = {objective(s, 'random'):.5f} | "
        f"J_spectral = {objective(s, 'spectral'):.5f}"
    )
