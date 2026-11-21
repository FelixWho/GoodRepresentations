"""Check what held-out Hermite contractions can and cannot certify.

No encoder or supervised predictor is fitted. Deterministic Gaussian quadrature
checks population identities, then independent sample blocks check the unbiased
residual diagnostic. Run from any directory with Python, NumPy, and SciPy.
"""
from pathlib import Path
import itertools
import json
import numpy as np
from scipy.special import roots_hermitenorm

OUT = Path(__file__).resolve().parent


def h3(u):
    d = u.shape[1]
    eye = np.eye(d)
    return (np.einsum('ni,nj,nk->nijk', u, u, u)
            - np.einsum('ni,jk->nijk', u, eye)
            - np.einsum('nj,ik->nijk', u, eye)
            - np.einsum('nk,ij->nijk', u, eye))


def h4(u):
    n, d = u.shape
    eye = np.eye(d)
    out = np.einsum('ni,nj,nk,nl->nijkl', u, u, u, u)
    for a, b in itertools.combinations(range(4), 2):
        left = [k for k in range(4) if k not in (a, b)]
        for inds in itertools.product(range(d), repeat=4):
            if inds[a] == inds[b]:
                out[(slice(None),) + inds] -= u[:, inds[left[0]]] * u[:, inds[left[1]]]
    for i, j, k, l in itertools.product(range(d), repeat=4):
        out[:, i, j, k, l] += eye[i, j]*eye[k, l]+eye[i, k]*eye[j, l]+eye[i, l]*eye[j, k]
    return out


def anchors(u, cubic=0., quartic=0.):
    weights = np.array([.4, .7, 1.])
    return ((u**3 - 3*u) @ weights / 6
            + .5*u[:, 0]*u[:, 1]
            + cubic*u[:, 0]*u[:, 1]*u[:, 2]
            + quartic*(u[:, 0]**2-1)*(u[:, 1]**2-1)/2)


def metrics(tensor):
    k, d = tensor.ndim, tensor.shape[0]
    total = float(np.sum(tensor*tensor))
    diag = float(sum(tensor[(i,)*k]**2 for i in range(d)))
    dscore = float(sum(np.sum(tensor[i, j]**2) for i in range(d) for j in range(d) if i != j))
    import math
    return {'order': k, 'tensor_norm_squared': total, 'mixed_chaos_energy': (total-diag)/math.factorial(k),
            'contraction_score': dscore, 'lower_energy_bound': dscore/math.factorial(k),
            'upper_energy_bound': dscore/(2*math.factorial(k-1))}


def estimate_offdiag(u, t):
    tensor = np.einsum('n,nijk->ijk', t, h3(u))/len(u)
    for i in range(u.shape[1]):
        tensor[i, i, :] = 0
    return tensor


def main():
    x, w = roots_hermitenorm(10)
    w = w/np.sqrt(2*np.pi)
    triples = np.array(list(itertools.product(range(10), repeat=3)))
    u = x[triples]
    ww = np.prod(w[triples], axis=1)
    results = {'description': 'Gaussian quadrature population checks and independent-block diagnostic',
               'quadrature': [], 'independent_block_checks': []}
    for name, c, q in [('additive_plus_quadratic', 0., 0.), ('mixed_cubic', .6, 0.),
                       ('quartic_blindspot', 0., 2.)]:
        t = anchors(u, c, q)
        t3 = np.einsum('n,n,nijk->ijk', ww, t, h3(u))
        t4 = np.einsum('n,n,nijkl->ijkl', ww, t, h4(u))
        row = {'case': name, 'cubic_amplitude': c, 'quartic_amplitude': q,
               'third_order': metrics(t3), 'fourth_order': metrics(t4)}
        results['quadrature'].append(row)
        assert np.isclose(row['third_order']['mixed_chaos_energy'], c*c, atol=1e-10)
        assert np.isclose(row['third_order']['contraction_score'], 6*c*c, atol=1e-10)
        assert np.isclose(row['fourth_order']['mixed_chaos_energy'], q*q, atol=1e-10)
        assert np.isclose(row['fourth_order']['contraction_score'], 16*q*q, atol=1e-9)
    rng = np.random.default_rng(261121)
    n, repeats = 4000, 300
    for name, c, q in [('null', 0., 0.), ('mixed_cubic', .6, 0.), ('quartic_blindspot', 0., 2.)]:
        cross, naive = [], []
        for _ in range(repeats):
            a = rng.standard_normal((n, 3)); b = rng.standard_normal((n, 3))
            ma = estimate_offdiag(a, anchors(a, c, q))
            mb = estimate_offdiag(b, anchors(b, c, q))
            cross.append(float(np.sum(ma*mb)))
            naive.append(float(np.sum(ma*ma)))
        results['independent_block_checks'].append({
            'case': name, 'sample_count_per_block': n, 'repeats': repeats,
            'true_score': 6*c*c, 'cross_mean': float(np.mean(cross)),
            'cross_standard_error': float(np.std(cross, ddof=1)/np.sqrt(repeats)),
            'single_block_squared_mean': float(np.mean(naive)),
            'single_block_squared_standard_error': float(np.std(naive, ddof=1)/np.sqrt(repeats))})
    (OUT/'results.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
