"""Held-out downstream probes for controlled-image representations.

`evaluate_probes` accepts dictionaries of NumPy arrays and returns only
JSON-compatible metrics. Preprocessing is fitted on the selected labeled
training subset. Ridge penalties and MLP checkpoints are selected on validation
data; test targets are used only for final evaluation.

These probes measure recoverability by specified predictors, not mutual
information or a proof that information has been erased.
"""

from dataclasses import dataclass
import time

import numpy as np


RIDGE_ALPHAS = np.asarray([0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2,
                           0.1, 1.0, 10.0, 100.0], dtype=np.float64)


@dataclass
class FeatureTransform:
    mean: np.ndarray
    matrix: np.ndarray
    diagnostics: dict

    def apply(self, features):
        return (np.asarray(features, dtype=np.float64) - self.mean) @ self.matrix


def fit_transform(features, kind, relative_floor=1e-8):
    """Fit centering and a linear transform using training features only.

    Global RMS and coordinate scaling use a standard-deviation floor of
    `relative_floor * global_rms`. Whitening floors covariance eigenvalues at
    `relative_floor * largest_eigenvalue`; it does not drop dimensions.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite two-dimensional training feature array')
    mean = x.mean(axis=0)
    centered = x - mean
    rms = float(np.sqrt(np.mean(centered ** 2)))
    safe_rms = max(rms, np.finfo(np.float64).tiny ** 0.25)
    covariance = centered.T @ centered / len(x)
    eigenvalues = np.linalg.eigvalsh(covariance).clip(min=0)
    largest = float(eigenvalues[-1])
    diagnostics = dict(kind=kind, fitted_examples=len(x), global_rms=rms,
                       covariance_min=float(eigenvalues[0]),
                       covariance_max=largest, relative_floor=relative_floor)
    if kind == 'raw':
        matrix = np.eye(x.shape[1]) / safe_rms
        diagnostics['description'] = 'Centered and divided by one global RMS'
    elif kind == 'standardized':
        std = np.sqrt(np.diag(covariance).clip(min=0))
        floor = relative_floor * safe_rms
        matrix = np.diag(1 / np.maximum(std, floor))
        diagnostics.update(std_floor=float(floor),
                           floored_coordinates=int(np.sum(std < floor)))
    elif kind == 'whitened':
        eigenvalues, vectors = np.linalg.eigh(covariance)
        eigenvalues = eigenvalues.clip(min=0)
        floor = max(relative_floor * largest, np.finfo(np.float64).tiny ** 0.5)
        matrix = (vectors * (1 / np.sqrt(np.maximum(eigenvalues, floor)))) @ vectors.T
        diagnostics.update(eigenvalue_floor=float(floor),
                           floored_directions=int(np.sum(eigenvalues < floor)))
    else:
        raise ValueError(f'Unknown transform: {kind}')
    return FeatureTransform(mean, matrix, diagnostics)


def mse_metrics(predictions, targets, strong_count, target_name=None,
                rho_strong=0.6, rho_weak=0.2):
    y = np.asarray(targets, dtype=np.float64)
    pred = np.asarray(predictions, dtype=np.float64)
    per_factor = np.mean((pred - y) ** 2, axis=0)
    result = dict(mse_all=float(per_factor.mean()),
                  mse_strong=float(per_factor[:strong_count].mean()),
                  mse_weak=float(per_factor[strong_count:].mean()),
                  mse_per_factor=per_factor.tolist())
    if target_name == 'shared':
        result.update(
            fraction_of_oracle_explainable_variance_strong=(1 - result['mse_strong']) / rho_strong,
            fraction_of_oracle_explainable_variance_weak=(1 - result['mse_weak']) / rho_weak,
        )
    return result


def fit_ridge(train_x, train_y, val_x, val_y, test_x, *, alphas=RIDGE_ALPHAS):
    """Select one penalty per output on validation MSE.

    The objective is mean squared error + alpha * squared coefficient norm,
    with an unpenalized intercept. Alpha zero is an SVD pseudoinverse with a
    machine-precision rank threshold; no fixed arbitrary rank is imposed.
    Test targets are deliberately not accepted by this function.
    """
    x_mean = train_x.mean(axis=0)
    y_mean = train_y.mean(axis=0)
    x = train_x - x_mean
    y = train_y - y_mean
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    projected_y = u.T @ y
    threshold = np.finfo(np.float64).eps * max(x.shape) * singular[0]
    best_mse = np.full(y.shape[1], np.inf)
    best_alpha = np.zeros(y.shape[1])
    best_coefficients = np.zeros((x.shape[1], y.shape[1]))
    for alpha in np.asarray(alphas, dtype=np.float64):
        if alpha < 0:
            raise ValueError('Ridge alpha must be nonnegative')
        if alpha == 0:
            gain = np.divide(1, singular, out=np.zeros_like(singular),
                             where=singular > threshold)
        else:
            gain = singular / (singular ** 2 + len(x) * alpha)
        coefficients = vt.T @ (gain[:, None] * projected_y)
        val_predictions = (val_x - x_mean) @ coefficients + y_mean
        errors = np.mean((val_predictions - val_y) ** 2, axis=0)
        improved = errors < best_mse
        best_mse[improved] = errors[improved]
        best_alpha[improved] = alpha
        best_coefficients[:, improved] = coefficients[:, improved]
    return dict(
        selected_alpha=best_alpha.tolist(),
        val_predictions=(val_x - x_mean) @ best_coefficients + y_mean,
        test_predictions=(test_x - x_mean) @ best_coefficients + y_mean,
        numerical_rank=int(np.sum(singular > threshold)),
        svd_threshold=float(threshold),
    )


def _fit_mlp(train_x, train_y, val_x, val_y, test_x, *, seed, epochs):
    import torch
    torch.set_num_threads(1)
    if epochs < 1:
        raise ValueError('MLP epochs must be positive')
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = torch.nn.Sequential(
            torch.nn.Linear(train_x.shape[1], 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, train_y.shape[1]),
        )
    target_mean = train_y.mean(axis=0)
    tx = torch.as_tensor(train_x, dtype=torch.float32)
    ty = torch.as_tensor(train_y - target_mean, dtype=torch.float32)
    vx = torch.as_tensor(val_x, dtype=torch.float32)
    vy = torch.as_tensor(val_y - target_mean, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.0002)
    rng = torch.Generator().manual_seed(seed + 19000)
    best_loss, best_epoch, best_state = np.inf, None, None
    for epoch in range(epochs + 1):
        if epoch % 5 == 0 or epoch == epochs:
            with torch.no_grad():
                loss = float((model(vx) - vy).square().mean())
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
                best_state = {name: value.detach().clone()
                              for name, value in model.state_dict().items()}
        if epoch == epochs:
            break
        for indices in torch.randperm(len(tx), generator=rng).split(128):
            optimizer.zero_grad()
            loss = (model(tx[indices]) - ty[indices]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite MLP training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
        schedule.step()
    model.load_state_dict(best_state)
    with torch.no_grad():
        val_predictions = model(vx).numpy().astype(np.float64) + target_mean
        test_predictions = model(torch.as_tensor(test_x, dtype=torch.float32)).numpy().astype(np.float64) + target_mean
    return dict(val_predictions=val_predictions, test_predictions=test_predictions,
                selected_epoch=best_epoch, max_epochs=epochs, hidden_width=64,
                activation='SiLU', batch_size=128, initial_learning_rate=0.002,
                seed=seed)


def evaluate_probes(features, targets, *, strong_count=16,
                    train_sizes=(512, 2048), seed=0, include_mlp=False,
                    mlp_epochs=150, rho_strong=0.6, rho_weak=0.2):
    """Evaluate nested-budget ridge probes and optional nonlinear probes.

    features = {'train': Z_train, 'val': Z_val, 'test': Z_test}
    targets = {'shared': {'train': S_train, ...},
               'view': {'train': X_train, ...}}

    Each target matrix has stronger factors first. `shared` means the unit-
    variance latent S; `view` means the noisy latent coordinates rendered into
    the image. The shared-coordinate Bayes MSE reference is 1-rho. It is a
    reference for the original coordinates, not a proof that a chosen image
    renderer or decoder attains it.
    """
    start = time.monotonic()
    z = {split: np.asarray(features[split], dtype=np.float64)
         for split in ('train', 'val', 'test')}
    if any(v.ndim != 2 or not np.isfinite(v).all() for v in z.values()):
        raise ValueError('Features must be finite matrices')
    if len({v.shape[1] for v in z.values()}) != 1:
        raise ValueError('Feature dimensions differ between splits')
    sizes = tuple(sorted(set(int(n) for n in train_sizes)))
    if not sizes or sizes[0] < 2 or sizes[-1] > len(z['train']):
        raise ValueError('Training budgets must fit the supplied training set')
    ys = {}
    for name, splits in targets.items():
        ys[name] = {split: np.asarray(splits[split], dtype=np.float64) for split in z}
        for split, array in ys[name].items():
            if array.ndim != 2 or len(array) != len(z[split]) or not np.isfinite(array).all():
                raise ValueError(f'Invalid target matrix {name}/{split}')
            if not 0 < strong_count < array.shape[1]:
                raise ValueError('Need nonempty stronger and weaker target groups')
        if len({a.shape[1] for a in ys[name].values()}) != 1:
            raise ValueError(f'Target dimensions differ: {name}')
    result = dict(
        split_sizes={key: len(value) for key, value in z.items()},
        feature_dimension=z['train'].shape[1], train_sizes=list(sizes),
        selection='Per-factor ridge alpha and overall-MSE MLP checkpoint use validation only',
        preprocessing='Fit on the selected labeled training subset only; nested first-N budgets',
        ridge_objective='mean squared error + alpha times squared coefficient norm',
        ridge_alpha_grid=RIDGE_ALPHAS.tolist(),
        shared_coordinate_bayes_mse=dict(strong=1-rho_strong, weak=1-rho_weak),
        metric_note='MSE is averaged over held-out objects and target factors; no clipping of normalized recovery',
        transforms={}, ridge={name: {} for name in ys}, mlp={}, seed=seed,
    )
    for n in sizes:
        for kind in ('raw', 'standardized', 'whitened'):
            transform = fit_transform(z['train'][:n], kind)
            transformed = {split: transform.apply(values[:n] if split == 'train' else values)
                           for split, values in z.items()}
            result['transforms'].setdefault(kind, {})[str(n)] = transform.diagnostics
            for name, y in ys.items():
                fitted = fit_ridge(transformed['train'], y['train'][:n],
                                   transformed['val'], y['val'], transformed['test'])
                baseline = np.broadcast_to(y['train'][:n].mean(axis=0), y['test'].shape)
                metrics = dict(
                    selected_alpha=fitted['selected_alpha'],
                    numerical_rank=fitted['numerical_rank'],
                    svd_threshold=fitted['svd_threshold'],
                    validation=mse_metrics(fitted['val_predictions'], y['val'], strong_count,
                                           name, rho_strong, rho_weak),
                    test=mse_metrics(fitted['test_predictions'], y['test'], strong_count,
                                     name, rho_strong, rho_weak),
                    train_mean_baseline_test=mse_metrics(baseline, y['test'], strong_count),
                )
                result['ridge'][name].setdefault(kind, {})[str(n)] = metrics
            if include_mlp and n == sizes[-1] and kind == 'whitened':
                for target_index, (name, y) in enumerate(ys.items()):
                    fitted = _fit_mlp(transformed['train'], y['train'][:n],
                                      transformed['val'], y['val'], transformed['test'],
                                      seed=seed + 101 * target_index, epochs=mlp_epochs)
                    val_predictions = fitted.pop('val_predictions')
                    test_predictions = fitted.pop('test_predictions')
                    result['mlp'][name] = dict(
                        **fitted, train_size=n, transform='whitened',
                        validation=mse_metrics(val_predictions, y['val'], strong_count,
                                               name, rho_strong, rho_weak),
                        test=mse_metrics(test_predictions, y['test'], strong_count,
                                         name, rho_strong, rho_weak),
                    )
    result['seconds'] = time.monotonic() - start
    return result
