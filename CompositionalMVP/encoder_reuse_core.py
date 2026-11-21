"""Differentiable, unclipped reuse primitives and frozen representation assays.

Only images/codes and opaque task outcomes enter these functions. No generator,
factor labels, renderer derivatives, or true task programs are imported.
"""
from __future__ import annotations
import copy
import hashlib
import math
import time
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch import nn
from image_reuse_engine import Program, ProgramBank, enumerate_programs


@dataclass(frozen=True)
class Config:
    warm_steps: int = 2000
    source_steps: int = 8000
    probe_steps: int = 600
    probe_restarts: int = 3
    support: int = 64
    query: int = 128
    block: int = 5
    base_batch: int = 256
    encoder_lr: float = .0003
    warm_lr: float = .0015
    mechanism_lr: float = .025
    task_weight: float = 1.
    gradient_clip: float = 10.
    soft_fraction: float = .35
    soft_topk: int = 8
    temperature_start: float = .15
    temperature_end: float = .002
    ridge: float = .001


def digest(model):
    out = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        out.update(k.encode()); out.update(v.detach().cpu().contiguous().numpy().tobytes())
    return out.hexdigest()


class Mechanisms(nn.Module):
    """Two exchangeably initialized, variance-one scalar binary mechanisms."""
    def __init__(self, seed=0, capacity=2):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        c = torch.randn(capacity, 4, generator=g)*.6
        c[:, 0] *= .2
        self.raw_coefficients = nn.Parameter(c)
        self.raw_scale = nn.Parameter(torch.zeros(()))
        self.raw_bias = nn.Parameter(torch.zeros(()))

    @property
    def coefficients(self):
        c = 4*torch.tanh(self.raw_coefficients/4)
        slope = c[:, 1:]
        norm=slope.double().square().sum(1,keepdim=True).sqrt()
        if not bool(torch.isfinite(norm).all()) or bool((norm==0).any()):
            raise FloatingPointError('Zero/nonfinite mechanism direction; unit norm cannot be relaxed')
        slope=(slope.double()/norm).to(slope.dtype)
        return torch.cat((c[:, :1], slope), 1)

    @property
    def scale(self):
        return (2.5*torch.tanh(self.raw_scale/2.5)).exp()

    @property
    def bias(self):
        return 4*torch.tanh(self.raw_bias/4)

    def forward(self, x, bank):
        # No input/intermediate clipping or hidden vector ports.
        cs = self.coefficients
        def binary(op, a, b):
            c = cs[op]
            return c[:, 0]+c[:, 1]*a+c[:, 2]*b+c[:, 3]*a*b
        result = x.new_empty((len(x), len(bank.programs)))
        for name, ids in bank.groups.items():
            if len(ids) == 0:
                continue
            coords, signs = bank.coords[ids], bank.signs[ids]
            if name == 'zero':
                value = x[:, coords[:, 0]]*signs[:, 0]
                value = torch.where(torch.isnan(bank.literal[ids]), value, bank.literal[ids])
            elif name == 'one':
                value = binary(bank.outer[ids], x[:, coords[:, 0]]*signs[:, 0],
                               x[:, coords[:, 1]]*signs[:, 1])
            else:
                a, b, c = (x[:, coords[:, j]]*signs[:, j] for j in range(3))
                if name == 'left':
                    value = binary(bank.outer[ids], binary(bank.inner[ids], a, b), c)
                else:
                    value = binary(bank.outer[ids], a, binary(bank.inner[ids], b, c))
            result[:, ids] = value*bank.root[ids]
        return self.scale*result+self.bias

    def describe(self):
        return dict(coefficients=self.coefficients.detach().tolist(),
                    output_scale=float(self.scale.detach()), output_bias=float(self.bias.detach()),
                    sha256=digest(self), trainable_parameters=sum(p.numel() for p in self.parameters()),
                    forward_clipping=False)


def bank_for(width, max_calls=2):
    return ProgramBank(enumerate_programs(width, 2, True, max_calls))


@torch.no_grad()
def route(model, bank, sx, sy, count=1, temperature=.002):
    pred = model(sx, bank)
    losses = (pred-sy).square().mean(0)
    if not torch.isfinite(losses).all():
        raise FloatingPointError('Nonfinite route loss; no clipping repair allowed')
    # enumerate_programs is ordered by call count then canonical index.
    ids = torch.argsort(losses, stable=True)[:min(count, len(losses))]
    weights = torch.softmax(-(losses[ids]-losses[ids[0]])/max(temperature, 1e-8), 0)
    return ids, weights, losses[ids]


def episode_indices(tasks, generator, config):
    return [(lambda ids: (ids[:config.support], ids[config.support:config.support+config.query]))(
        torch.randperm(len(x), generator=generator)) for x, _ in tasks]


def episode_codes(tasks, indices):
    return [(x[s], y[s], x[q], y[q]) for (x, y), (s, q) in zip(tasks, indices)]


def choose_routes(libraries, bank, episodes, step, total, config):
    warm = max(1, round(total*config.soft_fraction))
    count = config.soft_topk if step < warm else 1
    t = config.temperature_start*(config.temperature_end/config.temperature_start)**min(step/warm, 1)
    out = []
    for i, (sx, sy, _, _) in enumerate(episodes):
        model = libraries[0] if len(libraries) == 1 else libraries[i]
        ids, weights, _ = route(model, bank, sx, sy, count, t)
        out.append((bank.subset(ids), weights.detach(), ids.tolist()))
    return out


def mechanism_query_loss(libraries, query_codes, query_labels, routes):
    losses = []
    for i, (x, y, (active, weights, _)) in enumerate(zip(query_codes, query_labels, routes)):
        model = libraries[0] if len(libraries) == 1 else libraries[i]
        losses.append(((model(x, active)-y).square().mean(0)*weights).sum())
    return torch.stack(losses).mean()


def quadratic_features(x):
    # Batched or unbatched; all degree <=2 terms, including self-squares.
    d = x.shape[-1]
    i, j = torch.triu_indices(d, d)
    return torch.cat((torch.ones_like(x[..., :1]), x, x[..., i]*x[..., j]), -1)


def ridge_coefficients(features, y, ridge=.001):
    a, y64 = features.double(), y.double()
    penalty = torch.eye(a.shape[-1], dtype=a.dtype)*ridge
    penalty[0, 0] = 0.
    return torch.linalg.solve(a.transpose(-1, -2)@a+penalty,
                              a.transpose(-1, -2)@y64)


def quadratic_query_loss(support_codes, support_labels, query_codes, query_labels, ridge=.001):
    fs, fq = quadratic_features(support_codes), quadratic_features(query_codes)
    beta = ridge_coefficients(fs, support_labels, ridge)
    prediction = (fq.double()@beta).float()
    return (prediction-query_labels).square().mean(), beta


@torch.no_grad()
def source_score(libraries, bank, episodes):
    scores = []
    for i, (sx, sy, qx, qy) in enumerate(episodes):
        model = libraries[0] if len(libraries) == 1 else libraries[i]
        ids, _, _ = route(model, bank, sx, sy)
        scores.append(float((model(qx, bank.subset(ids))-qy).square().mean()/qy.var(unbiased=False).clamp_min(1e-12)))
    return float(np.mean(scores))


def fit_probe(train, val, seed, config=Config()):
    """Codes already have their specified basis and global outcome units."""
    bank = bank_for(train[0][0].shape[1])
    vg = torch.Generator().manual_seed(seed+17)
    val_ids = episode_indices(val, vg, config)
    ve = episode_codes(val, val_ids)
    best, best_score, records = None, float('inf'), []
    started = time.monotonic()
    for restart in range(config.probe_restarts):
        model = Mechanisms(seed+104729*restart)
        opt = torch.optim.Adam(model.parameters(), lr=config.mechanism_lr)
        g = torch.Generator().manual_seed(seed+31)  # paired blocks in every restart
        history, active = [], None
        for step in range(config.probe_steps+1):
            if step % 50 == 0 or step == config.probe_steps:
                score = source_score([model], bank, ve)
                history.append(dict(step=step, validation_nmse=score))
                if score < best_score:
                    best_score, best = score, copy.deepcopy(model)
            if step == config.probe_steps:
                break
            if step % config.block == 0:
                ids = episode_indices(train, g, config)
                episodes = episode_codes(train, ids)
                active = choose_routes([model], bank, episodes, step, config.probe_steps, config)
            opt.zero_grad()
            loss = mechanism_query_loss([model], [e[2] for e in episodes], [e[3] for e in episodes], active)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite fresh-probe training')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip); opt.step()
        records.append(dict(restart=restart, history=history))
    if best is None:
        raise RuntimeError('No finite probe checkpoint')
    best.eval().requires_grad_(False)
    return best, dict(selected_source_validation_nmse=best_score, restarts=records,
                     config=asdict(config), elapsed_seconds=time.monotonic()-started,
                     feature_normalization_added=False, outcome_normalization_added=False)


def metrics(pred, truth):
    p, y = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    mse = float(np.square(p-y).mean())
    return dict(mse=mse, normalized_mse=mse/max(float(y.var()), 1e-12),
                r2=1-mse/max(float(y.var()), 1e-12))


def target_split(n, seed, task_index):
    ids = np.random.default_rng(seed+1009*task_index).permutation(n)
    return ids[:128], ids[128:640]


def _linear_predict(sx, sy, qx, ridge=.001):
    a = np.column_stack((np.ones(len(sx)), sx)).astype(np.float64)
    b = np.column_stack((np.ones(len(qx)), qx)).astype(np.float64)
    penalty = np.eye(a.shape[1])*ridge; penalty[0, 0] = 0
    return b@np.linalg.solve(a.T@a+penalty, a.T@sy)


def shortcut_predictions(sx, sy, qx, calibration):
    pred = dict(constant=np.full((len(qx), 1), sy.mean()))
    pred['linear'] = _linear_predict(sx, sy, qx)
    for kind in ('single_affine', 'single_spline'):
        candidates = []
        for j in range(sx.shape[1]):
            if kind == 'single_affine':
                a, b = sx[:, j:j+1], qx[:, j:j+1]
            else:
                knots = np.quantile(calibration[:, j], np.arange(1, 17)/17)
                def basis(t): return np.column_stack((t, np.maximum(t[:, None]-knots, 0)))
                a, b = basis(sx[:, j]), basis(qx[:, j])
            fit = _linear_predict(a, sy, a)
            candidates.append((float(np.square(fit-sy).mean()), j, _linear_predict(a, sy, b)))
        _, j, p = min(candidates, key=lambda v: (v[0], v[1]))
        pred[kind] = p
    return pred


@torch.no_grad()
def evaluate(model, tasks, calibration, seed, *, noisy=None, controls=True, deletion=True):
    """Commit support-selected programs before reading outer-query labels."""
    bank = bank_for(calibration.shape[1])
    before = digest(model)
    result, predictions = {}, {}
    subbanks = {'zero_call': bank_for(calibration.shape[1], 0), 'one_call': bank_for(calibration.shape[1], 1)}
    for k in range(2):
        subbanks[f'remove_{k}'] = ProgramBank([p for p in bank.programs if
            (p.calls == 0 or (p.outer != k and (p.calls != 2 or p.inner != k)))])
    if deletion:
        for j in range(calibration.shape[1]):
            subbanks[f'drop_coordinate_{j}'] = ProgramBank([p for p in bank.programs if p.literal is not None or
                j not in p.coordinates[:(1 if p.calls == 0 else 2 if p.calls == 1 else 3)]])
    for level in (32, 128):
        records = []
        for ti, (x, y) in enumerate(tasks):
            support, query = target_split(len(x), seed, ti)
            support = support[:level]
            sx, sy, qx = x[support], y[support], x[query]
            ids, _, losses = route(model, bank, sx, sy)
            active = bank.subset(ids)
            # Every prediction and selected route is independent of y[query].
            outs = {'reuse': model(qx, active).numpy()}
            programs = {'reuse': int(ids[0])}
            if controls:
                for name, subbank in subbanks.items():
                    ix, _, _ = route(model, subbank, sx, sy)
                    outs[name] = model(qx, subbank.subset(ix)).numpy()
                    programs[name] = subbank.programs[int(ix[0])].describe()
                outs.update(shortcut_predictions(sx.numpy(), sy.numpy(), qx.numpy(), calibration))
            if noisy is not None:
                outs['noisy_query'] = model(noisy[ti][query], active).numpy()
            row = dict(task=f'task_{ti:02d}', support_size=level, support_indices=support.tolist(),
                       query_indices=query.tolist(), program=bank.programs[int(ids[0])].describe(),
                       program_index=int(ids[0]), support_mse=float(losses[0]),
                       baseline_programs=programs)
            # Only here do outer query labels enter, solely to compute metrics.
            for name, p in outs.items():
                row[name] = metrics(p, y[query].numpy())
                predictions[f'{level}_{ti:02d}_{name}'] = p
            records.append(row)
        result[str(level)] = records
    assert digest(model) == before
    return dict(test=result, library=model.describe(), frozen_library_before=before,
                frozen_library_after=digest(model), target_query_selection=False), predictions


def fit_scratch(tasks, calibration, seed, config=Config()):
    """Each target adapts mechanisms on support only, never outer queries."""
    result, models = {}, {}
    for level in (32, 128):
        rows = []
        for ti, (x, y) in enumerate(tasks):
            support, query = target_split(len(x), seed, ti); support = support[:level]
            half = level//2
            small = Config(**{**asdict(config), 'support': half, 'query': half})
            # The fixed two halves form the only training/selection episode.
            single = [(x[support], y[support])]
            bank = bank_for(x.shape[1])
            best, score, history = None, float('inf'), []
            for r in range(config.probe_restarts):
                model = Mechanisms(seed+104729*r+ti)
                opt = torch.optim.Adam(model.parameters(), lr=config.mechanism_lr)
                ep = [(x[support[:half]], y[support[:half]], x[support[half:]], y[support[half:]])]
                active = None
                for step in range(config.probe_steps+1):
                    if step % 50 == 0 or step == config.probe_steps:
                        ids, _, l = route(model, bank, single[0][0], single[0][1])
                        history.append(dict(restart=r, step=step, support_mse=float(l[0])))
                        if float(l[0]) < score:
                            best, score = copy.deepcopy(model), float(l[0])
                    if step == config.probe_steps: break
                    if step % config.block == 0:
                        active = choose_routes([model], bank, ep, step, config.probe_steps, small)
                    opt.zero_grad()
                    loss = mechanism_query_loss([model], [ep[0][2]], [ep[0][3]], active)
                    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip); opt.step()
            best.eval().requires_grad_(False)
            ids, _, _ = route(best, bank, x[support], y[support])
            pred = best(x[query], bank.subset(ids)).detach().numpy()
            rows.append(dict(task=f'task_{ti:02d}', scratch=metrics(pred, y[query].numpy()),
                             support_indices=support.tolist(), query_indices=query.tolist(), history=history,
                             inner_support=support[:half].tolist(), inner_query=support[half:].tolist()))
            models[f'{level}_{ti:02d}'] = best.state_dict()
        result[str(level)] = rows
    return result, models
