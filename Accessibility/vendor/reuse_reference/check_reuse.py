"""A controlled test of learning reusable scalar functions from observed edges.

This is an oracle-coordinate mechanism check, not a trained JEPA experiment.
All fitting uses U and raw observations Y. True function coefficients and the
observation graph enter generation and locked-model evaluation only.

The simulator deliberately satisfies a shared-function assumption. Negative
controls remove its observable signal or ask for orthogonal, unrelated tasks.
Population readout errors are calculated exactly in the known orthonormal
dictionary after saving each fitted head. No downstream labels choose a head.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import t

D = 5
R = 8
P = 12
N = 16384
N_SEEDS = 12
EDGES = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}
ALL_PAIRS = tuple(itertools.combinations(range(D), 2))
UNSEEN = tuple(pair for pair in ALL_PAIRS if pair not in EDGES)
OUT = Path(__file__).resolve().parent


def dictionary(u: np.ndarray) -> np.ndarray:
    """Centered orthonormal bounded functions under independent N(0,1) U."""
    q = ndtr(u)
    return np.stack(
        [np.sqrt(2.0) * f(2 * np.pi * k * q)
         for k in range(1, R // 2 + 1) for f in (np.sin, np.cos)], axis=-1
    )


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def fit_endpoint_spaces(u: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """Known dictionary, unknown graph/functions/mixing; one function per node.

    Two-fold cross-fit of the additive effect; aggregate all candidate pair
    moments, without using the graph. Eigenvectors of endpoint Gram matrices
    recover the shared scalar spans in the population model.
    """
    b = dictionary(u)
    design = np.concatenate([np.ones((len(u), 1)), u, b.reshape(len(u), -1)], axis=1)
    residual = np.empty_like(y)
    halves = np.array_split(np.arange(len(u)), 2)
    for test_idx, fit_idx in (halves, halves[::-1]):
        coef = np.linalg.lstsq(design[fit_idx], y[fit_idx], rcond=None)[0]
        residual[test_idx] = y[test_idx] - design[test_idx] @ coef
    # A fixed, data-estimated diagonal observation metric, shared by all pairs.
    residual /= np.maximum(np.std(y, axis=0, ddof=0), 1e-12)
    grams = np.zeros((D, R, R))
    moment_norms = {}
    for i, j in ALL_PAIRS:
        products = np.einsum('na,nb->nab', b[:, i], b[:, j]).reshape(len(u), R * R)
        c = (residual.T @ products / len(u)).reshape(P, R, R)
        grams[i] += np.einsum('pab,pcb->ac', c, c)
        grams[j] += np.einsum('pab,pac->bc', c, c)
        moment_norms[f'{i}-{j}'] = float(np.linalg.norm(c))
    coeffs = []
    gaps = []
    for gram in grams:
        vals, vecs = np.linalg.eigh(gram)
        v = vecs[:, -1]
        v *= 1 if v[np.argmax(np.abs(v))] >= 0 else -1
        coeffs.append(v)
        gaps.append(float(vals[-1] - vals[-2]))
    return np.asarray(coeffs), {'endpoint_gaps': gaps, 'pair_moment_norms': moment_norms}


def target_risks(v: np.ndarray, w: np.ndarray, pairs=UNSEEN) -> dict:
    alpha = np.einsum('ij,ij->i', v, w) ** 2
    risks = [float(np.clip(1 - alpha[i] * alpha[j], 0, 1)) for i, j in pairs]
    return {'mean': float(np.mean(risks)), 'per_pair': risks,
            'node_explained_variance': alpha.tolist()}


def exact_control(seed: int) -> dict:
    rng = np.random.default_rng(90000 + seed)
    w = unit_rows(rng.normal(size=(D, R)))
    b = rng.normal(size=(len(EDGES), P)) / np.sqrt(P)
    grams = np.zeros((D, R, R))
    for (i, j), be in zip(sorted(EDGES), b):
        c = np.einsum('p,a,b->pab', be, w[i], w[j])
        grams[i] += np.einsum('pab,pcb->ac', c, c)
        grams[j] += np.einsum('pab,pac->bc', c, c)
    v = np.stack([np.linalg.eigh(g)[1][:, -1] for g in grams])
    risk = target_risks(v, w)
    assert risk['mean'] < 1e-12
    return risk


def run_seed(seed: int) -> dict:
    world = np.random.default_rng(11000 + seed)
    w = unit_rows(world.normal(size=(D, R)))
    alt = world.normal(size=(D, R))
    alt -= np.einsum('ij,ij->i', alt, w)[:, None] * w
    alt = unit_rows(alt)
    additive = world.normal(size=(D, P)) / np.sqrt(D)
    mixing = unit_rows(world.normal(size=(len(EDGES), P)))
    sample = np.random.default_rng(21000 + seed)
    u = sample.normal(size=(N, D))
    b = dictionary(u)
    a = np.einsum('ndr,dr->nd', b, w)
    main = u @ additive
    noise = sample.normal(scale=0.5, size=(N, P))
    effects = np.stack([a[:, i] * a[:, j] for i, j in sorted(EDGES)], axis=1)
    y = main + effects @ mixing + noise
    # An independent observation view would use an independent noise draw and
    # the same underlying U. Therefore predicting it has this conditional mean.
    learned, diagnostics = fit_endpoint_spaces(u, y)
    null, null_diagnostics = fit_endpoint_spaces(u, main + noise)
    # The missing-node control removes every pair effect involving node four.
    visible_edges = np.asarray([4 not in edge for edge in sorted(EDGES)])
    missing, missing_diagnostics = fit_endpoint_spaces(
        u, main + effects[:, visible_edges] @ mixing[visible_edges] + noise
    )
    fixed = np.zeros((D, R)); fixed[:, 0] = 1.0
    random_fixed = unit_rows(np.random.default_rng(31000 + seed).normal(size=(D, R)))
    head_path = OUT / 'heads' / f'seed_{seed:02d}.npz'
    head_path.parent.mkdir(exist_ok=True)
    np.savez(head_path, learned=learned, null=null, missing=missing,
             fixed=fixed, random_fixed=random_fixed)
    digest = hashlib.sha256(head_path.read_bytes()).hexdigest()
    # No true coefficient access within fit; targets are evaluated only now.
    return {
        'seed': seed, 'head_file': str(head_path.relative_to(OUT)),
        'sha256': digest, 'learned_reused_unseen_pairs': target_risks(learned, w),
        'fixed_first_generic_mode': target_risks(fixed, w),
        'fixed_random_endpoint': target_risks(random_fixed, w),
        'learned_unrelated_targets': target_risks(learned, alt),
        'no_observable_interactions': target_risks(null, w),
        'missing_node_incident_tasks': target_risks(missing, w, [(i, 4) for i in range(4)]),
        'complete_fixed_dictionary_population_risk': 0.0,
        'diagnostics': diagnostics, 'null_diagnostics': null_diagnostics,
        'missing_diagnostics': missing_diagnostics,
    }


def summarize(runs: list[dict], key: str) -> dict:
    a = np.asarray([run[key]['mean'] for run in runs])
    se = float(np.std(a, ddof=1) / np.sqrt(len(a)))
    radius = float(t.ppf(0.975, len(a) - 1) * se)
    return {'mean': float(np.mean(a)), 'seed_sd': float(np.std(a, ddof=1)),
            'descriptive_t_interval_95': [float(np.mean(a) - radius), float(np.mean(a) + radius)]}


def main() -> None:
    exact = exact_control(0)
    runs = [run_seed(seed) for seed in range(N_SEEDS)]
    keys = ['learned_reused_unseen_pairs', 'fixed_first_generic_mode',
            'fixed_random_endpoint', 'learned_unrelated_targets',
            'no_observable_interactions', 'missing_node_incident_tasks']
    output = {
        'status': 'Exploratory oracle-coordinate mechanism test; not a trained JEPA result',
        'config': {'d': D, 'univariate_dictionary_dimension': R, 'observation_dimension': P,
                   'unlabeled_samples': N, 'seeds': N_SEEDS,
                   'observed_edges': sorted(EDGES), 'unseen_task_edges': UNSEEN,
                   'exposed_head_width': len(ALL_PAIRS),
                   'wide_fixed_dictionary_width': len(ALL_PAIRS) * R * R,
                   'noise_sd': 0.5, 'paired_primitive_persistence': 1.0,
                   'population_affine_readout': True, 'probe_coefficient_norm_at_most': 1.0,
                   'encoder_training': False, 'downstream_label_fitting': False,
                   'downstream_ood_parity_experiment': False},
        'exact_population_control': exact,
        'summary': {key: summarize(runs, key) for key in keys},
        'runs': runs,
    }
    path = OUT / 'results.json'
    path.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'config': output['config'], 'summary': output['summary']}, indent=2))


if __name__ == '__main__':
    main()
