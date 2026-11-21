"""Downstream costs of saved linear near-collapse: noise and finite-label probes.

Read-only with respect to training evidence. Fresh data have known Gaussian
shared factors. All MSEs average squared error over objects and factors in the
stated group. Probe labels are never used for feature preprocessing.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def groups(values, r):
    return dict(strong=float(np.mean(values[:r])), weak=float(np.mean(values[r:])),
                all=float(np.mean(values)))


def bayes_mse(w, rho, noise_ratio):
    """Optimal Gaussian conditional-mean MSE for S given W X + eta.

    eta has independent coordinates with std noise_ratio * sqrt(trace(WW')/d).
    Returns exact population values up to floating-point SVD arithmetic.
    """
    u, singular, vt = np.linalg.svd(w, full_matrices=False)
    rms = np.sqrt(np.sum(singular**2) / w.shape[0])
    sigma = noise_ratio * rms
    tolerance = np.finfo(float).eps * max(w.shape) * singular.max(initial=0)
    numerical_full_rank = bool(np.all(singular > tolerance))
    if sigma == 0:
        transmission = (singular > tolerance).astype(float)
        if numerical_full_rank:
            # Exact algebra avoids falsely attributing SVD roundoff to information loss.
            mse = 1 - rho
        else:
            mse = 1 - rho * ((vt**2).T @ transmission)
    else:
        transmission = singular**2 / (singular**2 + sigma**2)
        mse = 1 - rho * ((vt**2).T @ transmission)
    return mse, dict(noise_std=float(sigma), representation_rms=float(rms),
                     smallest_singular_value=float(singular[-1]),
                     condition_number=float(singular[0]/singular[-1]) if singular[-1] else None,
                     numerical_full_rank=numerical_full_rank)


def data(rng, n, rho):
    target = rng.standard_normal((n, len(rho)))
    x = np.sqrt(rho)*target + np.sqrt(1-rho)*rng.standard_normal(target.shape)
    return x, target


def feature_map(train, mode):
    """Train-only affine map; whitening is empirical, not population-oracle."""
    mean = train.mean(axis=0)
    centered = train - mean
    if mode == "raw":
        scale = max(float(np.sqrt(np.mean(centered**2))), np.finfo(float).tiny)
        matrix = np.eye(train.shape[1]) / scale
    elif mode == "standardized":
        scale = np.maximum(centered.std(axis=0), np.finfo(float).tiny)
        matrix = np.diag(1/scale)
    elif mode == "whitened":
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        tol = np.finfo(float).eps * max(centered.shape) * s[0]
        keep = s > tol
        matrix = vt[keep].T * (np.sqrt(len(train))/s[keep])
    else:
        raise ValueError(mode)
    return mean, matrix


def mse_stats(x, y):
    n = len(x)
    return x.T @ x/n, x.T @ y/n, np.mean(y**2, axis=0)


def coefficient_mse(coef, stats):
    xx, xy, yy = stats
    return np.maximum(yy - 2*np.sum(coef*xy, axis=0)
                      + np.sum(coef*(xx @ coef), axis=0), 0)


def fit_probe(train, ytrain, valid, yvalid, test, ytest, mode, alphas, r):
    mean, transform = feature_map(train, mode)
    target_mean = ytrain.mean(axis=0)
    xt = (train-mean) @ transform
    xv = (valid-mean) @ transform
    xe = (test-mean) @ transform
    yt, yv, ye = (y-target_mean for y in (ytrain, yvalid, ytest))
    _, s, vt = np.linalg.svd(xt, full_matrices=False)
    # Eigenvalues of the feature second moment. The penalty convention is
    # mean squared residual per target + alpha * ||coefficient||^2.
    eig = s**2 / len(xt)
    projected_xy = vt @ (xt.T @ yt/len(xt))
    valid_stats = mse_stats(xv @ vt.T, yv)
    test_stats = mse_stats(xe @ vt.T, ye)
    best = {name: (np.inf, None, None, None) for name in ('strong', 'weak')}
    for alpha in alphas:
        denominator = eig + alpha
        if alpha == 0:
            reciprocal = np.zeros_like(eig)
            keep = s > np.finfo(float).eps * max(xt.shape) * s[0]
            reciprocal[keep] = 1/eig[keep]
        else:
            reciprocal = 1/denominator
        coef = reciprocal[:, None] * projected_xy
        val_each = coefficient_mse(coef, valid_stats)
        for name, sl in [('strong', slice(None, r)), ('weak', slice(r, None))]:
            score = float(val_each[sl].mean())
            if score < best[name][0]:
                test_each = coefficient_mse(coef[:, sl],
                    (test_stats[0], test_stats[1][:, sl], test_stats[2][sl]))
                best[name] = (score, float(alpha), float(test_each.mean()),
                              test_each.tolist())
    return dict(preprocessing=mode, retained_preprocessing_dimensions=int(transform.shape[1]),
                validation_mse={k: v[0] for k, v in best.items()},
                selected_alpha={k: v[1] for k, v in best.items()},
                test_mse={k: v[2] for k, v in best.items()},
                per_factor_test_mse={k: v[3] for k, v in best.items()})


def self_test():
    rng = np.random.default_rng(943)
    rho = np.array([.6, .6, .2, .2])
    eye = np.eye(4)
    observed, _ = bayes_mse(eye, rho, .3)
    np.testing.assert_allclose(observed, 1-rho/(1+.3**2), atol=1e-14)
    collapse = np.diag([2., 1., 0., 0.])
    observed, _ = bayes_mse(collapse, rho, 0)
    np.testing.assert_allclose(observed, [.4, .4, 1., 1.], atol=1e-14)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    w = q @ np.diag([1., .5, .01, .0001])
    observed, _ = bayes_mse(w, rho, 0)
    np.testing.assert_allclose(observed, 1-rho, atol=1e-14)
    observed, info = bayes_mse(w, rho, .05)
    cross = np.sqrt(rho)[:, None] * w.T
    direct = 1-np.diag(cross @ np.linalg.solve(w @ w.T+info['noise_std']**2*eye, cross.T))
    np.testing.assert_allclose(observed, direct, atol=1e-12)
    x, y = data(rng, 1000, rho)
    mean, transform = feature_map(x @ w.T, 'whitened')
    white = (x @ w.T-mean) @ transform
    np.testing.assert_allclose(white.T @ white/len(white), eye, atol=1e-10)
    xv, yv = data(rng, 500, rho)
    xe, ye = data(rng, 1000, rho)
    baseline = fit_probe(x, y, xv, yv, xe, ye, 'whitened', [0, .1, 1], 2)
    encoded = fit_probe(x@w.T, y, xv@w.T, yv, xe@w.T, ye, 'whitened', [0, .1, 1], 2)
    np.testing.assert_allclose(list(baseline['test_mse'].values()),
                               list(encoded['test_mse'].values()), atol=1e-10)
    # The sufficient-statistic MSE formula must equal explicitly formed residuals.
    coef = rng.normal(size=(4, 4))
    np.testing.assert_allclose(coefficient_mse(coef, mse_stats(x, y)),
                               np.mean((x@coef-y)**2, axis=0), atol=1e-12)
    return ['identity Gaussian Bayes risk', 'exact collapse Bayes risk',
            'ill-conditioned invertible noiseless baseline', 'SVD versus covariance solve',
            'train-only whitening covariance', 'invertible-map probe invariance',
            'sufficient-statistic versus explicit MSE']


def describe(values):
    a = np.asarray(values)
    n = len(a)
    sd = float(a.std(ddof=1)) if n > 1 else None
    half = float(student_t.ppf(.975, n-1)*sd/np.sqrt(n)) if n > 1 else None
    mean = float(a.mean())
    return dict(mean=mean, sd=sd, ci95=[mean-half, mean+half] if half is not None else None,
                n=n, values=a.tolist())


def summarize(runs):
    summary = dict(analytic=[], probes=[], paired_probe_differences=[], paired_analytic_differences=[])
    methods = sorted({v['method'] for v in runs})
    for ratio in sorted({v['noise_ratio'] for run in runs for v in run['analytic']}):
        for method in methods:
            selected = [next(v for v in run['analytic'] if v['noise_ratio'] == ratio)
                        for run in runs if run['method'] == method]
            summary['analytic'].append(dict(method=method, noise_ratio=ratio,
                **{f'{group}_mse': describe([v['mse'][group] for v in selected])
                   for group in ['strong', 'weak']}))
        pairs = []
        for seed in sorted({run['seed'] for run in runs}):
            by_method = {run['method']: next(v for v in run['analytic'] if v['noise_ratio'] == ratio)
                         for run in runs if run['seed'] == seed}
            pairs.append({g: by_method['random']['mse'][g]-by_method['spectral']['mse'][g]
                          for g in ['strong', 'weak']})
        summary['paired_analytic_differences'].append(dict(noise_ratio=ratio,
            **{f'{g}_mse_random_minus_spectral': describe([v[g] for v in pairs])
               for g in ['strong', 'weak']}))
    settings = sorted({(v['noise_ratio'], v['labels'], v['preprocessing'])
                       for run in runs for v in run['probes']})
    for ratio, labels, mode in settings:
        for method in methods:
            selected = [next(v for v in run['probes'] if
                            (v['noise_ratio'], v['labels'], v['preprocessing']) == (ratio, labels, mode))
                        for run in runs if run['method'] == method]
            summary['probes'].append(dict(method=method, noise_ratio=ratio, labels=labels,
                preprocessing=mode,
                **{f'{g}_test_mse': describe([v['test_mse'][g] for v in selected])
                   for g in ['strong', 'weak']}))
        pairs = []
        for seed in sorted({run['seed'] for run in runs}):
            by_method = {run['method']: next(v for v in run['probes'] if
                            (v['noise_ratio'], v['labels'], v['preprocessing']) == (ratio, labels, mode))
                         for run in runs if run['seed'] == seed}
            pairs.append({g: by_method['random']['test_mse'][g]-by_method['spectral']['test_mse'][g]
                          for g in ['strong', 'weak']})
        summary['paired_probe_differences'].append(dict(noise_ratio=ratio, labels=labels,
            preprocessing=mode,
            **{f'{g}_test_mse_random_minus_spectral': describe([v[g] for v in pairs])
               for g in ['strong', 'weak']}))
    return summary


def write_report(output, summary, config):
    lines = ['# Downstream costs of linear near-collapse', '',
        'Existing checkpoints are evaluated without retraining. All reported errors are '
        '**mean squared error (MSE) for predicting unit-variance shared latent factors**. '
        'Lower is better. The population optimal MSE from the original noiseless input '
        'is 0.4 for stronger factors and 0.8 for weaker factors; always predicting zero gives 1.', '',
        '## Protocol', '',
        f"- {len(config['seeds'])} paired anchor seeds, two training methods; all requested seeds included.",
        '- Independent downstream data, matched across methods within each seed.',
        f"- Label budgets: {config['labels']}; validation objects: {config['validation']}; test objects: {config['test']}.",
        '- Centering, global scaling, coordinate standardization, and empirical whitening use only the probe training features.',
        '- Ridge strength minimizes validation MSE separately for the strong and weak target groups. Test labels are never used for selection.',
        '- The label budgets count regression fitting labels. Validation additionally uses the separately stated number of labeled objects.',
        '- Representation noise is independent Gaussian noise added **before** preprocessing. Its per-coordinate standard deviation is the stated fraction of population representation RMS. It is a specified robustness scenario, not noise measured in the original training runs.',
        '- Summary uncertainty is sample SD and paired 95% t intervals over checkpoint/downstream-data seeds, not uncertainty over independent deployments.', '',
        '## Population-optimal prediction under representation noise', '',
        '| Noise std / representation RMS | Random: weak MSE | Spectral: weak MSE | Paired difference (95% CI) |',
        '|---|---:|---:|---|']
    for delta in summary['paired_analytic_differences']:
        ratio = delta['noise_ratio']
        rows = {r['method']: r for r in summary['analytic'] if r['noise_ratio'] == ratio}
        d = delta['weak_mse_random_minus_spectral']
        ci = d['ci95']
        lines.append(f"| {ratio:g} | {rows['random']['weak_mse']['mean']:.6f} | {rows['spectral']['weak_mse']['mean']:.6f} | {d['mean']:.6f} ({ci[0]:.6f}, {ci[1]:.6f}) |" if ci else
                     f"| {ratio:g} | {rows['random']['weak_mse']['mean']:.6f} | {rows['spectral']['weak_mse']['mean']:.6f} | {d['mean']:.6f} |")
    lines += ['', '## Learned downstream probes', '',
        '| Noise ratio | Fit labels | Preprocessing | Random: weak test MSE | Spectral: weak test MSE | Paired difference (95% CI) |',
        '|---|---:|---|---:|---:|---|']
    for delta in summary['paired_probe_differences']:
        key = tuple(delta[k] for k in ['noise_ratio', 'labels', 'preprocessing'])
        rows = {r['method']: r for r in summary['probes'] if tuple(r[k] for k in ['noise_ratio', 'labels', 'preprocessing']) == key}
        d = delta['weak_test_mse_random_minus_spectral']
        ci = d['ci95']
        text = f"{d['mean']:.6f} ({ci[0]:.6f}, {ci[1]:.6f})" if ci else f"{d['mean']:.6f}"
        lines.append(f"| {key[0]:g} | {key[1]} | {key[2]} | {rows['random']['weak_test_mse']['mean']:.6f} | {rows['spectral']['weak_test_mse']['mean']:.6f} | {text} |")
    lines += ['', '## Interpretation and limits', '',
        'Every main checkpoint is numerically full rank. In exact noiseless arithmetic, '
        'an invertible linear encoder preserves all input information, so both methods '
        'have the same population-optimal error. Empirical whitening is an explicit '
        'control for conditioning: without representation noise and with more fitting '
        'objects than dimensions, whitened ridge predictions should agree across '
        'invertible encoders up to numerical precision.', '',
        'A raw/standardized ridge gap therefore measures the cost of geometry under '
        'that probe protocol, not irreversible information loss. A positive population '
        'Bayes-MSE gap after added noise shows that suppressed directions are more '
        'fragile to that specified perturbation; no decoder can recover the resulting '
        'lost signal. Neither finding by itself establishes the cost for arbitrary '
        'nonlinear downstream tasks or natural-image models.', '',
        'The exact population calculation uses W = U diag(s) V-transpose. With noise '
        'variance sigma-squared, direction j retains a fraction s_j-squared / '
        '(s_j-squared + sigma-squared) of its linear observation signal. Factor i has '
        'MSE 1 minus rho_i times the sum of those fractions weighted by V_ij-squared. '
        'The implementation uses an SVD rather than inverting an ill-conditioned covariance.', '',
        '## Reproduction', '', 'From the repository root:', '', '```bash',
        '.venv/bin/python SIGReg/linear_downstream.py --self-test',
        '.venv/bin/python SIGReg/linear_downstream.py --output SIGReg/results/linear_downstream_20261101',
        '```', '',
        'Use a fresh output directory for a different configuration. Existing completed '
        'runs are resumed only after exact manifest and source-hash checks. '
        '[plan.json](plan.json) records settings, source hashes, checkpoint hashes, '
        'and versions. [summary.json](summary.json) includes strong-factor errors, '
        'per-seed values, and all confidence intervals. Each run JSON records '
        'per-factor errors and selected hyperparameters.', '']
    (output/'REPORT.md').write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints', type=Path, default=ROOT/'SIGReg/results/empirical_campaign')
    p.add_argument('--output', type=Path, default=ROOT/'SIGReg/results/linear_downstream_20261101')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--labels', type=int, nargs='+', default=[128, 512, 2048])
    p.add_argument('--validation', type=int, default=4096)
    p.add_argument('--test', type=int, default=8192)
    p.add_argument('--analytic-noise', type=float, nargs='+', default=[0, .001, .01, .03, .1])
    p.add_argument('--probe-noise', type=float, nargs='+', default=[0, .03])
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    checks = self_test()
    if args.self_test:
        print(json.dumps(dict(passed=checks), indent=2))
        return
    alphas = np.r_[0, np.logspace(-12, 4, 65)].tolist()
    config = dict(seeds=args.seeds, labels=args.labels, validation=args.validation,
                  test=args.test, analytic_noise=args.analytic_noise, probe_noise=args.probe_noise,
                  alphas=alphas, preprocessing=['raw', 'standardized', 'whitened'],
                  data_seed_offset=782000, tests=checks,
                  source_sha256=digest(__file__), python=platform.python_version(),
                  numpy=np.__version__, checkpoints={})
    for seed in args.seeds:
        for method in ['random', 'spectral']:
            for suffix in ['json', 'npz']:
                file = args.checkpoints/f'anchor_{method}_seed{seed}.{suffix}'
                config['checkpoints'][str(file.relative_to(ROOT))] = digest(file)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/'plan.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise RuntimeError('Manifest differs; choose a fresh output directory.')
    else:
        manifest.write_text(json.dumps(config, indent=2)+'\n')
    runs = []
    for seed in args.seeds:
        model = json.loads((args.checkpoints/f'anchor_random_seed{seed}.json').read_text())['model']
        rho = np.r_[np.full(model['r'], model['rho_good']), np.full(model['d']-model['r'], model['rho_bad'])]
        rng = np.random.default_rng(config['data_seed_offset']+seed)
        n = max(args.labels)+args.validation+args.test
        x, target = data(rng, n, rho)
        noise = rng.standard_normal((n, model['d']))
        splits = [slice(0, max(args.labels)), slice(max(args.labels), max(args.labels)+args.validation),
                  slice(max(args.labels)+args.validation, None)]
        for method in ['random', 'spectral']:
            path = args.output/f'{method}_seed{seed}.json'
            if path.exists():
                runs.append(json.loads(path.read_text()))
                continue
            start = time.monotonic()
            file = args.checkpoints/f'anchor_{method}_seed{seed}.npz'
            w = np.load(file)['W']
            z = x @ w.T
            run = dict(method=method, seed=seed, model=model, analytic=[], probes=[])
            for ratio in args.analytic_noise:
                errors, info = bayes_mse(w, rho, ratio)
                run['analytic'].append(dict(noise_ratio=ratio, mse=groups(errors, model['r']),
                                           per_factor_mse=errors.tolist(), **info))
            for ratio in args.probe_noise:
                _, info = bayes_mse(w, rho, ratio)
                features = z + info['noise_std']*noise
                train, valid, test = (features[s] for s in splits)
                yt, yv, ye = (target[s] for s in splits)
                for labels in args.labels:
                    for mode in config['preprocessing']:
                        result = fit_probe(train[:labels], yt[:labels], valid, yv, test, ye,
                                           mode, alphas, model['r'])
                        run['probes'].append(dict(labels=labels, noise_ratio=ratio,
                                                  noise_std=info['noise_std'], **result))
            run['seconds'] = time.monotonic()-start
            path.write_text(json.dumps(run, indent=2)+'\n')
            runs.append(run)
            print(f'{method} seed {seed}: {run["seconds"]:.2f}s', flush=True)
    summary = summarize(runs)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    write_report(args.output, summary, config)
    print(args.output/'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
