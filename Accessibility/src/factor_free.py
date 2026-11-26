"""Observation-fitted interaction maps on arbitrary five-dimensional coordinates."""
from pathlib import Path
import time
import numpy as np
import torch
from .common import read_json, sha
from .order_features import capped_ridge
from .order_world import stream
from .reusable import (PAIRS, PredictionHead, compress, fit_neural, fit_shared_moments,
                       moment_features, neural_features, whitening)
from .track_common import standardize


def quadratic(u, linear=False):
    """All 15 degree-two monomials, including squares; optional five linear terms."""
    i, j = np.triu_indices(u.shape[1])
    result = u[:, i]*u[:, j]
    return np.column_stack((u, result)) if linear else result


def invertible_mixing(seed):
    generator = np.random.default_rng(stream('factor_free', 'linear_mixing', seed))
    left = np.linalg.qr(generator.normal(size=(5, 5)))[0]
    right = np.linalg.qr(generator.normal(size=(5, 5)))[0]
    return (left*np.geomspace(1., 8., 5))@right.T


def nonlinear_mixing(z, inverse=False):
    """Triangular shear: each new coordinate depends on the previous original one."""
    result = z.copy()
    if inverse:
        for i in range(1, z.shape[1]):
            result[:, i] -= .5*np.tanh(result[:, i-1])
    else:
        result[:, 1:] += .5*np.tanh(z[:, :-1])
    return result


def quadratic_control(z, mixing, cutoff=1e-8):
    """Check the complete-space theorem, separately from nonlinear target claims."""
    targets = {k:np.column_stack([a[:, i]*a[:, j] for i, j in PAIRS]) for k, a in z.items()}
    evidence = {}
    for linear in (False, True):
        predictions = []
        for transformed in (False, True):
            features = {k:quadratic(a@mixing if transformed else a, linear) for k, a in z.items()}
            mean, white, _ = whitening(features['reference'], cutoff)
            design = {k:np.column_stack((np.ones(len(a)), (a-mean)@white)) for k, a in features.items()}
            beta = np.linalg.lstsq(design['label_train'], targets['label_train'], rcond=cutoff)[0]
            ols = design['test']@beta
            n = min(32, len(z['label_train']))
            beta, norm, _, _ = capped_ridge(design['label_train'][:n, 1:], targets['label_train'][:n],
                design['label_validation'][:n, 1:], targets['label_validation'][:n], [0., .01, 1.], .5)
            predictions.append((ols, design['test']@beta, norm))
        errors = dict(ols_max_difference=float(np.max(abs(predictions[0][0]-predictions[1][0]))),
                      capped_ridge_max_difference=float(np.max(abs(predictions[0][1]-predictions[1][1]))),
                      quadratic_target_max_residual=float(np.max(abs(predictions[1][0]-targets['test']))),
                      largest_capped_norm=float(max(p[2].max() for p in predictions)))
        if max(errors[k] for k in errors if k!='largest_capped_norm')>1e-7:
            raise AssertionError(f'Complete quadratic-space invariance failed: {errors}')
        evidence['polynomial20' if linear else 'quadratic15'] = errors
    return evidence


class ProjectedShared(PredictionHead):
    """The observation objective learns five projections jointly with shared functions."""
    def __init__(self, cfg, outputs):
        super().__init__(cfg, 'shared', outputs)
        self.projection = torch.nn.Parameter(torch.eye(5))

    def raw(self, u):
        return self.head(u@self.projection).squeeze(-1)

    def forward(self, u, reference):
        features = self.features(u, reference)
        return self.additive(u@self.projection).sum(1)+self.decoder(features), features


def fit_projected(data, observations, cfg, seed, device):
    """Fit only observation prediction; validation observations select the update."""
    torch.manual_seed(seed % (2**63-1))
    model = ProjectedShared(cfg, observations['fit'].shape[1]).to(device)
    tensor = lambda a:torch.as_tensor(a, dtype=torch.float32, device=device)
    fit, validation, reference = [tensor(data[k]) for k in ['fit', 'validation', 'reference']]
    target, validation_target = [tensor(observations[k]) for k in ['fit', 'validation']]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    generator = torch.Generator(device=device).manual_seed(seed % (2**63-1))
    best, selected, history = float('inf'), None, []
    for step in range(1, cfg['steps']+1):
        ids = torch.randint(len(fit), (cfg['batch'],), generator=generator, device=device)
        prediction, _ = model(fit[ids], reference[:1024])
        loss = (prediction-target[ids]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite projected-head objective')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%cfg['validation_every']==0 or step==cfg['steps']:
            with torch.no_grad():
                prediction, _ = model(validation, reference[:1024])
                score = float((prediction-validation_target).square().mean())
            history.append(dict(step=step, validation_mse=score))
            if score<best:
                best = score
                selected = {k:v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(selected)
    model.eval()
    with torch.no_grad():
        raw = model.raw(reference)
    state = dict(mean=raw.mean(0).cpu().numpy(), scale=torch.sqrt(raw.var(0, unbiased=False)+1e-6).cpu().numpy(),
                 kind='shared', objective='prediction', history=history)
    return model, state


def fit_features(out, data, observations, cfg, seed, device, baseline_path=None):
    """Return frozen maps that accept original inputs; downstream labels are absent."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    u, normalization = standardize(data)
    x, observation_normalization = standardize(observations)
    transform = lambda a:(a-normalization['mean'])/normalization['scale']
    methods = dict(quadratic15=quadratic, polynomial20=lambda a:quadratic(a, linear=True))
    details = {name:dict(fitting_seconds=0., feature_parameters=0) for name in methods}
    states = dict(input_mean=normalization['mean'], input_scale=normalization['scale'],
                  observation_mean=observation_normalization['mean'], observation_scale=observation_normalization['scale'])
    started = time.monotonic()
    projection, info = compress(quadratic(data['fit']), u['fit'], x['fit'], 10, cfg['covariance_cutoff'])
    methods['quadratic_compressed10'] = lambda a:quadratic(a)@projection
    states['quadratic_projection'] = projection
    details['quadratic_compressed10'] = dict(info, fitting_seconds=time.monotonic()-started, feature_parameters=projection.size)
    started = time.monotonic()
    model, state = fit_projected(u, x, cfg, stream('factor_free', 'projected_shared', seed), device)
    torch.save(dict(weights=model.cpu().state_dict(), normalization=state, config=cfg), out/'projected_shared10.pt')
    model.to(device)
    methods['projected_shared10'] = lambda a:neural_features(model, state, transform(a))
    details['projected_shared10'] = dict(fitting_seconds=time.monotonic()-started, history=state['history'],
        feature_parameters=sum(p.numel() for p in model.head.parameters())+model.projection.numel(),
        fitted_parameters=sum(p.numel() for p in model.parameters()), projection_condition=float(np.linalg.cond(model.projection.detach().cpu())))
    if baseline_path is None:
        started = time.monotonic()
        moments = fit_shared_moments(u['fit'], x['fit'], seed, cfg['covariance_cutoff'])
        np.savez_compressed(out/'shared_moments10.npz', **moments)
        details['shared_moments10'] = dict(fitting_seconds=time.monotonic()-started, feature_parameters=20)
        started = time.monotonic()
        neural, neural_state = fit_neural(u['fit'], u['fit_view'], x['fit'],
            (u['validation'], u['validation_view'], x['validation']), u['reference'], cfg,
            stream(cfg['namespace'], 'shared_prediction', seed), 'shared', 'prediction', device)
        torch.save(dict(weights=neural.cpu().state_dict(), normalization=neural_state, config=cfg), out/'shared_prediction10.pt')
        neural.to(device)
        details['shared_prediction10'] = dict(fitting_seconds=time.monotonic()-started,
            feature_parameters=sum(p.numel() for p in neural.head.parameters()))
        baseline_transform = transform
        reference = np.tanh(2*u['reference'])
        tanh_mean, tanh_scale = reference.mean(0), np.maximum(reference.std(0), 1e-6)
    else:
        baseline_path = Path(baseline_path)
        source = read_json(baseline_path/'frozen.json')
        names = ['fixed_states.npz', 'shared_moments.npz', 'shared_prediction.pt']
        for name in names:
            if sha(baseline_path/name)!=source['state_hashes'][name]:
                raise ValueError('Historical head hash mismatch: '+str(baseline_path/name))
        with np.load(baseline_path/'fixed_states.npz') as prior:
            mu, scale = prior['input_mean'], prior['input_scale']
            tanh_mean, tanh_scale = prior['tanh_mean'], prior['tanh_scale']
        baseline_transform = lambda a:(a-mu)/scale
        moments = dict(np.load(baseline_path/'shared_moments.npz'))
        checkpoint = torch.load(baseline_path/'shared_prediction.pt', map_location='cpu', weights_only=False)
        neural = PredictionHead(checkpoint['config'], 'shared', x['fit'].shape[1]).to(device)
        neural.load_state_dict(checkpoint['weights'])
        neural.eval()
        neural_state = checkpoint['normalization']
        for name, prior_name in [('shared_moments10', 'shared_moments'), ('shared_prediction10', 'shared_prediction')]:
            details[name] = dict(source['methods'][prior_name], fitting_seconds=0., historical_checkpoint_reused=True)
        details['historical_sources'] = {str(baseline_path/name):sha(baseline_path/name) for name in names}
    methods['shared_moments10'] = lambda a:moment_features(baseline_transform(a), moments, seed)
    methods['shared_prediction10'] = lambda a:neural_features(neural, neural_state, baseline_transform(a))
    def tanh(a):
        q = (np.tanh(2*baseline_transform(a))-tanh_mean)/tanh_scale
        return np.column_stack([q[:, i]*q[:, j] for i, j in PAIRS])
    methods['fixed_tanh10'] = tanh
    details['fixed_tanh10'] = dict(fitting_seconds=0., feature_parameters=0)
    states.update(tanh_mean=tanh_mean, tanh_scale=tanh_scale)
    np.savez_compressed(out/'fixed_states.npz', **states)
    return methods, details
