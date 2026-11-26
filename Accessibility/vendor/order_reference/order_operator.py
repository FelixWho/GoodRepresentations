"""NumPy reference for a covariance-normalized interaction-order diagnostic.

All matrices refer to one declared PRODUCT input reference. A diagonal sample
covariance does not establish that its coordinates are independent or represent
world primitives. Pass the ENTIRE feature vector available to the downstream
linear reader, including retained base coordinates and their covariance with
the head. This module neither identifies primitives nor trains an encoder.

The mixed-contrast matrix is a weighted high-order ANOVA covariance, not an
unweighted high-order fraction. Its generalized largest eigenvalue can exceed
one. The scalar trace divided by feature dimension is an average, not a bound
valid for every readout direction. Numerical estimates are not confidence bounds.
"""

from itertools import combinations
from math import comb, sqrt
import numpy as np


def _matrix(values, name):
    out = np.asarray(values, dtype=float)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] == 0:
        raise ValueError(f"{name} must be a nonempty [samples, features] array")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must contain finite values")
    return out


def _weights(n, weights):
    if weights is None:
        return np.full(n, 1.0 / n)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n,) or not np.isfinite(weights).all():
        raise ValueError("weights must be a finite vector with one entry per row")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("weights must be nonnegative with positive sum")
    return weights / weights.sum()


def center_and_covariance(features, *, weights=None):
    """Return mean and reference covariance of the full retained feature vector.

    Uses normalized quadrature/empirical expectation weights, hence 1/N when
    unspecified. This is an exact population covariance for an exact quadrature,
    and a plug-in covariance (not the N-1 estimator) for ordinary samples.
    Include all downstream features in this call; do not whiten blocks apart.
    """
    values = _matrix(features, "features")
    weights = _weights(len(values), weights)
    mean = weights @ values
    centered = values - mean
    covariance = centered.T @ (weights[:, None] * centered)
    return mean, (covariance + covariance.T) / 2


def alternating_contrast(feature_fn, inputs, independent_inputs, subset):
    """Evaluate the alternating coordinate-replacement contrast Delta_subset.

    feature_fn maps [N,d] to [N,m] (or [N] for a scalar). The two input arrays
    have equal [N,d] shape. Their rows must represent independent paired draws
    from the declared product reference, or an exact quadrature for that pair.
    This statistical condition cannot be inferred from array values.

    Coordinate substitutions are applied only to the callable's inputs. No
    raw observation masking or true-factor interventions are implied.
    """
    x = _matrix(inputs, "inputs")
    xp = _matrix(independent_inputs, "independent_inputs")
    if x.shape != xp.shape:
        raise ValueError("inputs and independent_inputs must have equal shape")
    subset = tuple(int(i) for i in subset)
    if len(set(subset)) != len(subset) or any(i < 0 or i >= x.shape[1] for i in subset):
        raise ValueError("subset must contain distinct valid coordinate indices")
    result = None
    expected_shape = None
    for r in range(len(subset) + 1):
        for replaced in combinations(subset, r):
            corner = x.copy()
            if replaced:
                columns = list(replaced)
                corner[:, columns] = xp[:, columns]
            value = _matrix(feature_fn(corner), "feature_fn output")
            if len(value) != len(x):
                raise ValueError("feature_fn must retain the sample dimension")
            if expected_shape is None:
                expected_shape = value.shape
                result = np.zeros_like(value)
            elif value.shape != expected_shape:
                raise ValueError("feature_fn output shape changed between corners")
            result += (-1.0 if r % 2 else 1.0) * value
    return result


def estimate_order_matrix(feature_fn, inputs, independent_inputs, k, *,
                          subsets=None, subset_mode="all", weights=None):
    """Compute S_k = 2^(-k-1) sum_|A|=k+1 E[Delta_A H Delta_A H.T].

    Default: enumerate all coordinate subsets. For stochastic subset sampling,
    pass their list and subset_mode='uniform'. That list MUST have been drawn
    uniformly, independently of the reference input draws; duplicates are fine.
    The function multiplies the average subset matrix by binomial(d,k+1), so
    the stochastic result estimates the SUM penalty, not the average penalty.
    A hand-picked nonuniform list does not give the same estimator.

    weights describes the expectation over paired rows. The result is PSD up
    to floating-point roundoff. It uses no derivatives. For a population ANOVA,
    S_k = sum_|T|>k binomial(|T|,k+1) E[H_T H_T.T].
    """
    x = _matrix(inputs, "inputs")
    xp = _matrix(independent_inputs, "independent_inputs")
    if x.shape != xp.shape:
        raise ValueError("inputs and independent_inputs must have equal shape")
    d = x.shape[1]
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= d:
        raise ValueError("k must be an integer satisfying 1 <= k <= d")
    if subset_mode not in {"all", "uniform"}:
        raise ValueError("subset_mode must be 'all' or 'uniform'")
    if k == d:
        values = _matrix(feature_fn(x), "feature_fn output")
        if len(values) != len(x):
            raise ValueError("feature_fn must retain the sample dimension")
        return np.zeros((values.shape[1], values.shape[1]))
    q = k + 1
    all_subsets = list(combinations(range(d), q))
    if subsets is None:
        if subset_mode != "all":
            raise ValueError("uniform sampling requires an explicit sampled subset list")
        subsets = all_subsets
    else:
        subsets = [tuple(sorted(int(i) for i in item)) for item in subsets]
    if not subsets:
        raise ValueError("subsets must be nonempty")
    for subset in subsets:
        if len(subset) != q or len(set(subset)) != q or any(i < 0 or i >= d for i in subset):
            raise ValueError("every subset must contain k+1 distinct valid coordinates")
    if subset_mode == "all" and (len(subsets) != len(all_subsets) or set(subsets) != set(all_subsets)):
        raise ValueError("subset_mode='all' requires each coordinate subset exactly once")
    weights = _weights(len(x), weights)
    out = None
    for subset in subsets:
        delta = alternating_contrast(feature_fn, x, xp, subset)
        covariance = delta.T @ (weights[:, None] * delta)
        out = covariance if out is None else out + covariance
    out *= comb(d, q) / (len(subsets) * 2.0 ** q)
    return (out + out.T) / 2


def generalized_order_diagnostics(covariance, order_matrix, *, rank_rtol=1e-10):
    """Analyze S relative to positive-definite full reference covariance C.

    Uses symmetric whitening, with a declared RELATIVE numerical rank check.
    Never adds ridge and never silently drops a null direction. Singular or
    numerically rank-deficient C raises ValueError. A positive-definite but
    extremely ill-conditioned covariance requires an explicit revised rank
    tolerance and a justified statistical/numerical treatment by the caller.

    largest_generalized_eigenvalue = sup_a (a.T S a)/(a.T C a).
    The returned dangerous_readout has reference variance one. Raw trace
    statistics depend on feature scaling. Whitened mean trace is still only an
    average and can dilute a bad direction across safe coordinates.
    """
    c = np.asarray(covariance, dtype=float)
    s = np.asarray(order_matrix, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] == 0 or s.shape != c.shape:
        raise ValueError("C and S must be nonempty square matrices of equal shape")
    if not np.isfinite(c).all() or not np.isfinite(s).all():
        raise ValueError("C and S must contain finite values")
    if not 0 <= rank_rtol < 1:
        raise ValueError("rank_rtol must lie in [0,1)")
    for name, matrix in (("C", c), ("S", s)):
        scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
        if np.max(np.abs(matrix - matrix.T)) > 1e-10 * scale:
            raise ValueError(f"{name} must be symmetric")
    c = (c + c.T) / 2
    s = (s + s.T) / 2
    values, vectors = np.linalg.eigh(c)
    if values[-1] <= 0:
        raise ValueError("C must be positive definite; no ridge was added")
    threshold = rank_rtol * values[-1]
    if values[0] <= threshold:
        raise ValueError("C is singular or numerically rank deficient; no ridge or rank truncation was applied")
    svals = np.linalg.eigvalsh(s)
    sscale = max(float(np.max(np.abs(svals))), np.finfo(float).tiny)
    if svals[0] < -1e-10 * sscale:
        raise ValueError("S must be positive semidefinite")
    invsqrt = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
    normalized = invsqrt @ s @ invsqrt
    normalized = (normalized + normalized.T) / 2
    eig, eigvec = np.linalg.eigh(normalized)
    direction = invsqrt @ eigvec[:, -1]
    dimension = len(c)
    return {
        'largest_generalized_eigenvalue': float(max(0.0, eig[-1])),
        'raw_trace': float(np.trace(s)),
        'raw_mean_trace': float(np.trace(s) / dimension),
        'whitened_trace': float(np.trace(normalized)),
        'whitened_mean_trace': float(np.trace(normalized) / dimension),
        'whitened_eigenvalues': eig.tolist(),
        'dangerous_readout': direction.tolist(),
        'reference_dimension': dimension,
        'reference_condition_number': float(values[-1] / values[0]),
        'relative_rank_tolerance': float(rank_rtol),
        'absolute_rank_threshold': float(threshold),
    }


def parity_gram_certificate(epsilon_upper):
    """Population implication, NOT a confidence interval from a plug-in score.

    Requires a certified upper bound epsilon<1/2 on the largest normalized
    UNWEIGHTED forbidden-order covariance; the weighted S_k score is a valid
    conservative upper bound at population level. Also requires identified
    product-reference factors, parity halves, and d>2k. Center/normalize with
    respect to the FULL reference, not independently within each parity half.

    Returns a*C <= G_plus,G_minus <= b*C and the resulting span transfer factor
    kappa=b/a. These are second-moment Grams of the reference-centered features,
    not within-split centered covariances. The risk implication only applies
    when the prediction error belongs to this certified feature span. A
    low-order target outside the span still requires an approximation bound.
    An empirical epsilon estimate alone does not meet these assumptions.
    """
    epsilon = float(epsilon_upper)
    if not np.isfinite(epsilon) or not 0 <= epsilon < 0.5:
        raise ValueError("requires a certified population upper bound 0 <= epsilon < 1/2")
    # Equivalent to 1 +/- 2 sqrt(epsilon*(1-epsilon)); stable near 1/2.
    low = (sqrt(1.0 - epsilon) - sqrt(epsilon)) ** 2
    high = (sqrt(1.0 - epsilon) + sqrt(epsilon)) ** 2
    return {
        'epsilon_upper': epsilon,
        'lower_gram_factor': low,
        'upper_gram_factor': high,
        'span_transfer_factor': high / low,
        'status': 'population implication under documented assumptions; not an empirical confidence bound',
    }
