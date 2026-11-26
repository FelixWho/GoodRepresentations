"""Small, label-free linear heads on a fixed six-product dictionary."""
from itertools import combinations
import numpy as np

PAIRS = tuple(combinations(range(4), 2))


def matchings(items):
    if not items:
        yield ()
        return
    first, rest = items[0], items[1:]
    for j, second in enumerate(rest):
        for tail in matchings(rest[:j] + rest[j+1:]):
            yield ((first, second),) + tail


MATCHINGS = tuple(matchings(tuple(range(6))))
GROUPS = np.zeros((15, 3, 6))
for k, groups in enumerate(MATCHINGS):
    for j, group in enumerate(groups):
        GROUPS[k, j, list(group)] = 1 / np.sqrt(2)


def products(u):
    return np.stack([u[..., i]*u[..., j] for i, j in PAIRS], axis=-1)


def inverse_root(c, rcond=1e-10):
    values, vectors = np.linalg.eigh(c)
    if values[0] <= rcond*values[-1]:
        raise ValueError(f'Rank deficient head covariance: {values}')
    return (vectors / np.sqrt(values)) @ vectors.T


def fit_linear(x, y, rcond=1e-10):
    xm, ym = x.mean(0), y.mean(0)
    a, b = x-xm, y-ym
    # Small covariance solve; rcond applies to covariance eigenvalues.
    beta = np.linalg.pinv(a.T @ a, rcond=rcond, hermitian=True) @ (a.T @ b)
    return dict(beta=beta, intercept=ym-xm @ beta,
                condition=float(np.linalg.cond(a.T @ a)))


def predict(fit, x):
    return x @ fit['beta'] + fit['intercept']


def cross_inputs(x):
    return x.reshape(-1, x.shape[-1]), x[::-1].reshape(-1, x.shape[-1])


def prediction_metrics(fit, x, y, target_mean):
    mse = float(np.mean((predict(fit, x)-y)**2))
    baseline = float(np.mean((y-target_mean)**2))
    return dict(mse=mse, explained_variance=1-mse/baseline,
                target_baseline_mse=baseline)


def fit_dictionary(u):
    p = products(u).reshape(-1, 6)
    base = u.reshape(-1, 4)
    return dict(product_mean=p.mean(0), product_std=p.std(0),
                base_mean=base.mean(0), base_std=base.std(0))


def transform_dictionary(u, norm):
    return ((u-norm['base_mean'])/norm['base_std'],
            (products(u)-norm['product_mean'])/norm['product_std'])


def prepare_head(a, base, p, rcond):
    flat = p.reshape(-1, 6)
    if len(a):
        h = flat @ a.T
        covariance = np.cov(h, rowvar=False, bias=True)
        white = inverse_root(covariance, rcond)
        effective = white @ a
    else:
        effective = a.copy()
    h = p @ effective.T
    r = np.concatenate((base, h), axis=-1)
    rf, target = r.reshape(-1, r.shape[-1]), flat
    fitted = dict(matrix=a, effective_matrix=effective,
                  access=fit_linear(rf, target, rcond))
    rx, _ = cross_inputs(r)
    _, py = cross_inputs(p)
    fitted['common_prediction'] = fit_linear(rx, py, rcond)
    if len(a):
        hx, hy = cross_inputs(h)
        fitted['head_prediction'] = fit_linear(hx, hy, rcond)
        fitted['representation_prediction'] = fit_linear(rx, hy, rcond)
        fitted['head_target_mean'] = hy.mean(0)
        fitted['head_covariance_condition'] = float(np.linalg.cond(covariance))
    fitted['product_target_mean'] = target.mean(0)
    return fitted


def evaluate_head(fitted, base, p, norm):
    h = p @ fitted['effective_matrix'].T
    r = np.concatenate((base, h), axis=-1)
    rf, pf = r.reshape(-1, r.shape[-1]), p.reshape(-1, 6)
    error = np.mean((predict(fitted['access'], rf)-pf)**2, axis=0)
    rx, _ = cross_inputs(r)
    _, py = cross_inputs(p)
    result = dict(product_errors=error, raw_product_errors=error*norm['product_std']**2,
                  mean_error=float(error.mean()), worst_error=float(error.max()),
                  p90_error=float(np.quantile(error, .9)),
                  common_prediction=prediction_metrics(fitted['common_prediction'], rx, py,
                                                       fitted['product_target_mean']))
    if h.shape[-1]:
        hx, hy = cross_inputs(h)
        result['head_prediction'] = prediction_metrics(fitted['head_prediction'], hx, hy,
                                                       fitted['head_target_mean'])
        result['representation_prediction'] = prediction_metrics(
            fitted['representation_prediction'], rx, hy, fitted['head_target_mean'])
    return result


def sorted_group(correlation):
    order = np.argsort(-correlation, kind='stable')
    canonical = lambda g: tuple(sorted(tuple(sorted(v)) for v in g))
    target = canonical(order.reshape(3, 2))
    return next(i for i, groups in enumerate(MATCHINGS) if canonical(groups) == target)


def fit_heads(fit_u, selection_u, rng, margin=.02, rcond=1e-10):
    """No evaluation set or latent labels enter this API."""
    norm = fit_dictionary(fit_u)
    base, p = transform_dictionary(fit_u, norm)
    sb, sp = transform_dictionary(selection_u, norm)
    centered = p-p.mean(axis=1, keepdims=True)
    k = centered[0].T @ centered[1] / (p.shape[1]-1)
    k = (k+k.T)/2
    variance = np.var(p, axis=1, ddof=1)
    correlation = np.diag(k)/np.sqrt(variance[0]*variance[1])
    candidates = [prepare_head(a, base, p, rcond) for a in GROUPS]
    validation = [evaluate_head(h, sb, sp, norm) for h in candidates]
    scores = np.array([v['head_prediction']['explained_variance'] for v in validation])
    sorted_id = sorted_group(correlation)
    coverage = np.array([v['product_errors'] for v in validation])
    feasible = np.all(coverage <= coverage[sorted_id]+margin, axis=1)
    best = int(np.argmax(scores))
    matched = int(np.argmax(np.where(feasible, scores, -np.inf)))
    random_group = int(rng.integers(15))
    projection, _ = np.linalg.qr(rng.normal(size=(6, 3)))
    matrices = dict(base_only=np.empty((0, 6)), full_expansion=np.eye(6),
                    top_three=np.eye(6)[np.argsort(-correlation**2, kind='stable')[:3]],
                    random_products=np.eye(6)[rng.choice(6, 3, replace=False)],
                    random_projection=projection.T)
    heads = {key: prepare_head(a, base, p, rcond) for key, a in matrices.items()}
    ids = dict(random_balanced=random_group, sorted_balanced=sorted_id,
               full_covariance=best, coverage_constrained=matched)
    heads.update({key: candidates[i] for key, i in ids.items()})
    info = dict(group_indices=ids, individual_correlations=correlation,
                fit_cross_covariance=k, selection_candidates=validation,
                coverage_feasible=feasible, selection_scores=scores)
    return norm, heads, candidates, info


def covariance_diagnostic(first, second, norm):
    def covariance(u):
        p = transform_dictionary(u, norm)[1]
        p = p-p.mean(axis=1, keepdims=True)
        k = p[0].T @ p[1]/(p.shape[1]-1)
        return (k+k.T)/2
    k1, k2 = covariance(first), covariance(second)
    mask = ~np.eye(6, dtype=bool)
    signal = float(np.sum(k1[mask]*k2[mask]))
    total = float(np.sum(k1*k2))
    return dict(first=k1, second=k2, off_diagonal_energy=signal,
                total_energy=total, off_diagonal_fraction=signal/total,
                observed_off_diagonal_energy=float((np.sum(k1[mask]**2)+np.sum(k2[mask]**2))/2),
                noise_energy=float(np.sum((k1[mask]-k2[mask])**2)/2))
