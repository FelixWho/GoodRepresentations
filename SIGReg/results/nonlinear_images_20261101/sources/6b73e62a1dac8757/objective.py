"""Expected finite-batch SIGReg in the linear Gaussian two-view model."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize


@dataclass(frozen=True)
class Model:
    d: int = 4096
    r: int = 2048
    n: int = 256
    lam: float = 0.05
    rho_good: float = 0.6
    rho_bad: float = 0.2

    def __post_init__(self):
        if not (isinstance(self.d, int) and isinstance(self.r, int)
                and 1 <= self.r < self.d):
            raise ValueError("Require integer 1 <= r < d.")
        if not isinstance(self.n, int) or self.n < 2:
            raise ValueError("Require integer batch size n >= 2.")
        if not 0 < self.lam < 1:
            raise ValueError("Require 0 < lam < 1.")
        if not 0 < self.rho_bad <= self.rho_good < 1:
            raise ValueError("Require 0 < rho_bad <= rho_good < 1 (equality is a control).")

    @property
    def alpha(self):
        return self.r / self.d

    @property
    def beta(self):
        return self.lam / (1 - self.lam)

    @property
    def costs(self):
        return np.array([(1 - self.rho_good) / 2, (1 - self.rho_bad) / 2])


class EppsPulley:
    """Official MINIMAL.md quadrature, including its factor of N and doubling."""

    def __init__(self, n, knots=17, t_max=3.0):
        if n < 2 or int(n) != n or knots < 2 or t_max <= 0:
            raise ValueError("Require integer n >= 2, knots >= 2, and t_max > 0.")
        self.n = int(n)
        self.t = np.linspace(0.0, t_max, knots)
        self.phi = np.exp(-self.t**2 / 2)
        self.weights = np.full(knots, 2 * t_max / (knots - 1))
        self.weights[[0, -1]] /= 2
        self.weights *= self.phi

    def __call__(self, v, derivative=0):
        v = np.asarray(v, dtype=float)
        if np.any(~np.isfinite(v)) or np.any(v < 0):
            raise ValueError("Variances must be finite and nonnegative.")
        q = self.t**2
        cf = np.exp(-v[..., None] * q / 2)
        if derivative == 0:
            terms = self.n * (cf - self.phi)**2 + 1 - cf**2
        elif derivative == 1:
            terms = q * (-(self.n - 1) * cf**2 + self.n * cf * self.phi)
        elif derivative == 2:
            terms = q**2 * ((self.n - 1) * cf**2 - self.n / 2 * cf * self.phi)
        else:
            raise ValueError("derivative must be 0, 1, or 2.")
        return np.sum(self.weights * terms, axis=-1)

    def continuous(self, v):
        """Whole-real-line Gaussian window; not the implemented quadrature."""
        v = np.asarray(v)
        return np.sqrt(2 * np.pi) * (
            (self.n - 1) / np.sqrt(2 * v + 1)
            - 2 * self.n / np.sqrt(v + 2) + self.n / np.sqrt(3) + 1
        )


@lru_cache(maxsize=256)
def beta_quadrature(d, r, order=96):
    """Normalized Gauss-Jacobi rule for Beta(r/2, (d-r)/2).

    Golub-Welsch with normalized weights avoids the overflowing normalization
    constant in unnormalized Jacobi rules at large, asymmetric dimensions.
    """
    if not 1 <= r < d or order < 2:
        raise ValueError("Require 1 <= r < d and order >= 2.")
    a, b = (d - r) / 2 - 1, r / 2 - 1
    total = a + b
    k = np.arange(order, dtype=float)
    diag = np.empty(order)
    diag[0] = (b - a) / (total + 2)
    diag[1:] = (b*b - a*a) / ((2*k[1:] + total) * (2*k[1:] + total + 2))
    k = k[1:]
    ratio = np.ones_like(k)
    ratio[1:] = (k[1:] + total) / (2*k[1:] + total - 1)
    off = np.sqrt(4*k*(k+a)*(k+b)*ratio
                  / ((2*k+total)**2 * (2*k+total+1)))
    nodes, vectors = eigh_tridiagonal(diag, off)
    weights = vectors[0]**2
    return (nodes + 1) / 2, weights / weights.sum()


def certificate(model):
    ep = EppsPulley(model.n)
    cg, cb = model.costs
    q4 = float(ep.weights @ ep.t**4)
    b0 = float(ep(1))
    k = (model.alpha * cg + (1-model.alpha) * cb + model.beta*b0) / cg
    h = (model.n-1) * q4
    threshold = float(2*model.beta*h*k / (model.alpha * (cb-cg))) if cb > cg else None
    spectral_slope = cb + model.beta*float(ep(0, 1))
    return dict(Q4=q4, B0=b0, H=h, K=float(k), threshold=threshold,
                d_plus_2=model.d+2,
                collapse_certified=bool(threshold is not None and model.d+2 > threshold),
                spectral_zero_slope=float(spectral_slope),
                spectral_full_rank_certified=bool(spectral_slope < 0),
                Gprime_at_one=float(ep(1, 1)),
                half_rank_coefficient=float(ep.weights @ (ep.t**4*np.exp(-ep.t**2))/2))


def restricted_asymptotic(model):
    """Limit in the two-variance family as d,N grow with N/d fixed and positive."""
    ep = EppsPulley(model.n)
    curvature = float(ep.weights @ (ep.t**4*np.exp(-ep.t**2))/2)
    critical_ratio = model.alpha * (model.costs[1]-model.costs[0]) / (2*model.beta*curvature)
    delta = min(1/model.alpha, (model.costs[1]-model.costs[0])
                / (2*model.beta*(model.n/model.d)*curvature))
    return dict(critical_N_over_d=float(critical_ratio),
                limiting_s_good=float(1+(1-model.alpha)*delta),
                limiting_s_bad=float(1-model.alpha*delta))


def two_variance_objective(s, model, method="random", order=96):
    ep = EppsPulley(model.n)
    proportions = np.array([model.alpha, 1-model.alpha])
    alignment_grad = proportions * model.costs
    if method == "random":
        p, weights = beta_quadrature(model.d, model.r, order)
        design = np.column_stack((p, 1-p))
        variances = design @ s
        regularizer = weights @ ep(variances)
        reg_grad = design.T @ (weights * ep(variances, 1))
    elif method == "spectral":
        regularizer = proportions @ ep(s)
        reg_grad = proportions * ep(s, 1)
    else:
        raise ValueError("method must be random or spectral.")
    return (float(alignment_grad @ s + model.beta*regularizer),
            alignment_grad + model.beta*reg_grad)


def optimize_two_variances(model, method="random", order=96):
    """Multistart constrained numerical solution, not a global certificate."""
    upper = certificate(model)["K"] / np.array([model.alpha, 1-model.alpha])
    starts = ([1, 1], [1/model.alpha, 0], [0, 1/(1-model.alpha)],
              [0, 0], [0.25, 0.25], [0.5/model.alpha, 0])
    results = []
    for start in starts:
        result = minimize(two_variance_objective, np.minimum(start, upper),
                          args=(model, method, order), jac=True, method="L-BFGS-B",
                          bounds=list(zip(np.zeros(2), upper)),
                          options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 500,
                                   "maxls": 50})
        if result.success:
            results.append(result)
    if not results:
        raise RuntimeError("All two-variance minimizations failed.")
    best = min(results, key=lambda result: result.fun)
    s = best.x
    proportions = np.array([model.alpha, 1-model.alpha])
    denom = proportions @ s**2
    rank = model.d * (proportions @ s)**2 / denom if denom > 0 else 0.0
    gradient = two_variance_objective(s, model, method, order)[1]
    projected = gradient.copy()
    projected[s < 1e-8] = np.minimum(gradient[s < 1e-8], 0)
    projected[s > upper-1e-8] = np.maximum(gradient[s > upper-1e-8], 0)
    return dict(s_good=float(s[0]), s_bad=float(s[1]), effective_rank=float(rank),
                objective=float(best.fun), successful_starts=len(results),
                kkt_residual=float(np.max(np.abs(projected))),
                gradient=gradient.tolist(),
                random_objective=two_variance_objective(s, model, "random", order)[0],
                spectral_objective=two_variance_objective(s, model, "spectral", order)[0])


def evaluate_matrix(w, model, directions=32768, seed=12345, chunk=1024):
    """Exact batch expectation; independent MC over directions with standard error."""
    if w.shape != (model.d, model.d) or directions < 2:
        raise ValueError("Expected d by d W and at least two evaluation directions.")
    ep = EppsPulley(model.n)
    eigenvalues = np.linalg.svd(w, compute_uv=False)**2
    column_power = (w*w).sum(axis=0)
    vg = float(column_power[:model.r].mean())
    vb = float(column_power[model.r:].mean())
    alignment = float(model.alpha*model.costs[0]*vg
                      + (1-model.alpha)*model.costs[1]*vb)
    rng = np.random.default_rng(seed)
    observations = []
    for start in range(0, directions, chunk):
        a = rng.normal(size=(min(chunk, directions-start), model.d))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        observations.append(ep((a*a) @ eigenvalues))
    observations = np.concatenate(observations)
    sliced = float(observations.mean())
    spectral = float(ep(eigenvalues).mean())
    rank = eigenvalues.sum()**2 / (eigenvalues @ eigenvalues) if eigenvalues[0] > 0 else 0
    return dict(alignment=alignment, variance_good=vg, variance_bad=vb,
                weak_to_good_ratio=vb/vg if vg > 0 else None,
                weak_trace_fraction=float(column_power[model.r:].sum()/column_power.sum())
                    if column_power.sum() > 0 else 0.0,
                relative_eigenvalue_ranks={str(tolerance): int(np.sum(eigenvalues > tolerance*eigenvalues[0]))
                    for tolerance in [1e-2, 1e-3, 1e-4, 1e-6]},
                effective_rank=float(rank), eigenvalues=eigenvalues.tolist(),
                random_regularizer=sliced, spectral_regularizer=spectral,
                random_objective=alignment + model.beta*sliced,
                random_objective_se=float(model.beta*observations.std(ddof=1)
                                          / np.sqrt(directions)),
                spectral_objective=alignment + model.beta*spectral,
                evaluation_directions=directions, evaluation_seed=seed)
