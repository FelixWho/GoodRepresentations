"""Bounded functional reuse on frozen, unlabeled image codes.

The learner accepts only opaque ``{\"x\": codes, \"y\": outcomes}`` tasks.
There is no encoder, factor matching, or privileged program/operator input in
this module.  A library contains M learned scalar binary functions
``c0 + c1*a + c2*b + c3*a*b``.  Every coefficient is learned from source task
I/O; the three nonconstant coefficients have unit Euclidean norm.  This generic
unit-variance convention for independent standardized ports fixes internal
units without providing a primitive's identity.  Routing is an exhaustive
finite search over zero, one, and two calls;
two-call trees use three distinct code coordinates, every order, both tree
orientations, and every operator assignment.  Optional signed routing charges
all leaf/root sign choices to the finite program count.

Source fitting alternates support-only routing with query-gradient updates of
the shared library.  Source validation selects checkpoints/restarts.  The
library and its shared output calibration are frozen before target support is
read.  Target support selects one finite program; it cannot fit coefficients.
These are continuous bilinear mechanisms in a specified hypothesis class, not
an unconstrained discovery claim or a claim of physical-factor recovery.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class ReuseConfig:
    steps: int = 600
    restarts: int = 4
    learning_rate: float = 0.025
    train_support_size: int = 64
    train_query_size: int = 128
    route_interval: int = 5
    validate_every: int = 50
    warmup_fraction: float = 0.35
    soft_topk: int = 8
    temperature_start: float = 0.15
    temperature_end: float = 0.002
    signed_programs: bool = True
    coefficient_bound: float = 4.0
    input_bound: float = 6.0
    intermediate_bound: float = 12.0
    gradient_clip: float = 10.0
    support_sizes: tuple[int, ...] = (8, 32, 128)
    query_size: int = 512
    evaluation_repeats: int = 1
    fit_scratch: bool = True
    fit_shuffled: bool = True
    # Scratch gets exactly the same optimizer-update/restart budget as source
    # fitting, but it sees only this target's support labels.
    scratch_steps: int | None = None
    scratch_restarts: int | None = None
    num_threads: int = 1


@dataclass(frozen=True)
class Program:
    calls: int
    coordinates: tuple[int, int, int]
    inner: int = 0
    outer: int = 0
    shape: int = 0
    leaf_signs: tuple[int, int, int] = (1, 1, 1)
    root_sign: int = 1
    literal: float | None = None

    def describe(self) -> dict:
        result = asdict(self)
        if self.literal is not None:
            text = str(self.literal)
        else:
            leaves = [f"{s:+d}*x[{i}]" for i, s in zip(self.coordinates, self.leaf_signs)]
            if self.calls == 0:
                text = leaves[0]
            elif self.calls == 1:
                text = f"f{self.outer}({leaves[0]},{leaves[1]})"
            elif self.shape == 0:
                text = f"f{self.outer}(f{self.inner}({leaves[0]},{leaves[1]}),{leaves[2]})"
            else:
                text = f"f{self.outer}({leaves[0]},f{self.inner}({leaves[1]},{leaves[2]}))"
            if self.root_sign < 0:
                text = f"-({text})"
        result["text"] = text
        return result


def enumerate_programs(width: int, capacity: int = 2, signed: bool = True,
                       max_calls: int = 2) -> tuple[Program, ...]:
    """A data-independent, explicitly charged finite search space."""
    if width < 1 or capacity < 1 or max_calls not in (0, 1, 2):
        raise ValueError("Positive width/capacity and max_calls in {0,1,2} required")
    signs = (-1, 1) if signed else (1,)
    programs = [Program(0, (0, 0, 0), literal=value) for value in (0.0, -1.0, 1.0)]
    programs += [Program(0, (i, i, i), leaf_signs=(s, 1, 1))
                 for i in range(width) for s in signs]
    if max_calls >= 1:
        programs += [Program(1, (i, j, j), outer=op,
                             leaf_signs=(a, b, 1), root_sign=r)
                     for i, j in itertools.product(range(width), repeat=2)
                     for op in range(capacity)
                     for a, b in itertools.product(signs, repeat=2)
                     for r in signs]
    if max_calls >= 2:
        programs += [Program(2, coords, inner=inner, outer=outer,
                             shape=shape, leaf_signs=leaf_signs, root_sign=root)
                     for coords in itertools.permutations(range(width), 3)
                     for inner, outer in itertools.product(range(capacity), repeat=2)
                     for shape in (0, 1)
                     for leaf_signs in itertools.product(signs, repeat=3)
                     for root in signs]
    return tuple(programs)


class ProgramBank:
    """Compiled integer routing; these tensors are never trainable."""

    def __init__(self, programs: Sequence[Program]):
        self.programs = tuple(programs)
        self.coords = torch.tensor([p.coordinates for p in programs], dtype=torch.long)
        self.signs = torch.tensor([p.leaf_signs for p in programs], dtype=torch.float32)
        self.root = torch.tensor([p.root_sign for p in programs], dtype=torch.float32)
        self.inner = torch.tensor([p.inner for p in programs], dtype=torch.long)
        self.outer = torch.tensor([p.outer for p in programs], dtype=torch.long)
        self.calls = torch.tensor([p.calls for p in programs], dtype=torch.long)
        self.shape = torch.tensor([p.shape for p in programs], dtype=torch.bool)
        self.literal = torch.tensor([math.nan if p.literal is None else p.literal
                                     for p in programs], dtype=torch.float32)
        self.groups = {
            "zero": torch.where(self.calls == 0)[0],
            "one": torch.where(self.calls == 1)[0],
            "left": torch.where((self.calls == 2) & ~self.shape)[0],
            "right": torch.where((self.calls == 2) & self.shape)[0],
        }

    def subset(self, indices) -> "ProgramBank":
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        return ProgramBank([self.programs[int(i)] for i in indices])


class BilinearLibrary(nn.Module):
    """All binary mechanism coefficients and one shared output affine map."""

    def __init__(self, capacity: int, config: ReuseConfig, seed: int):
        super().__init__()
        self.config = config
        generator = torch.Generator().manual_seed(seed)
        # Exchangeable random mechanisms.  No coefficient is set to implement
        # a named primitive; their linear and interaction terms start alike.
        initial = torch.randn(capacity, 4, generator=generator) * 0.6
        initial[:, 0] *= 0.2
        self.raw_coefficients = nn.Parameter(initial)
        self.log_output_scale = nn.Parameter(torch.zeros(()))
        self.raw_output_bias = nn.Parameter(torch.zeros(()))

    @property
    def coefficients(self):
        b = self.config.coefficient_bound
        bounded = b * torch.tanh(self.raw_coefficients / b)
        # For independent centered unit-variance a,b, the variance of
        # c1*a+c2*b+c3*a*b is ||c[1:]||^2.  Fixing this norm prevents an
        # arbitrary internal scale from fitting all mixed source trees while
        # breaking repeated-operator transfer.  No target label sets it.
        slopes = bounded[:, 1:]
        slopes = slopes / slopes.square().sum(1, keepdim=True).clamp_min(1e-10).sqrt()
        return torch.cat((bounded[:, :1], slopes), dim=1)

    def binary(self, op, a, b):
        c = self.coefficients[op]
        return c[:, 0] + c[:, 1] * a + c[:, 2] * b + c[:, 3] * a * b

    def forward(self, x: torch.Tensor, bank: ProgramBank):
        # All computation is local to one scalar input at a leaf or one pair
        # at a mechanism.  There is no task embedding or dense task head.
        raw = x.new_empty((len(x), len(bank.programs)))
        for kind, indices in bank.groups.items():
            if len(indices) == 0:
                continue
            coords, signs = bank.coords[indices], bank.signs[indices]
            if kind == "zero":
                value = x[:, coords[:, 0]] * signs[:, 0]
                value = torch.where(torch.isnan(bank.literal[indices]),
                                    value, bank.literal[indices])
            elif kind == "one":
                a = x[:, coords[:, 0]] * signs[:, 0]
                b = x[:, coords[:, 1]] * signs[:, 1]
                value = self.binary(bank.outer[indices], a, b)
            else:
                a, b, c = (x[:, coords[:, j]] * signs[:, j] for j in range(3))
                left, right = (a, b) if kind == "left" else (b, c)
                inner = self.binary(bank.inner[indices], left, right).clamp(
                    -self.config.intermediate_bound, self.config.intermediate_bound)
                outer_left, outer_right = (inner, c) if kind == "left" else (a, inner)
                value = self.binary(bank.outer[indices], outer_left, outer_right)
            raw[:, indices] = value * bank.root[indices]
        scale = self.log_output_scale.clamp(-2.5, 2.5).exp()
        bias = self.config.coefficient_bound * torch.tanh(
            self.raw_output_bias / self.config.coefficient_bound)
        return scale * raw + bias

    def describe(self) -> dict:
        with torch.no_grad():
            return {
                "mechanism_class": "c0+c1*a+c2*b+c3*a*b",
                "nonconstant_coefficient_norm": 1.0,
                "unit_convention": "variance-one on independent centered unit-variance ports; no outcome or factor labels used to set this convention",
                "coefficients": self.coefficients.tolist(),
                "output_scale": float(self.log_output_scale.clamp(-2.5, 2.5).exp()),
                "output_bias": float(self.config.coefficient_bound * torch.tanh(
                    self.raw_output_bias / self.config.coefficient_bound)),
                "trainable_parameters": sum(p.numel() for p in self.parameters()),
                "sha256": _model_digest(self),
            }


def _model_digest(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _tasks(tasks, label: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    entries = tasks.items() if isinstance(tasks, Mapping) else enumerate(tasks)
    result = []
    for name, task in entries:
        if not isinstance(task, Mapping) or set(task) != {"x", "y"}:
            raise ValueError(f"{label}/{name}: task must have exactly the keys x and y")
        def array(value):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            return np.array(value, dtype=np.float32, copy=True)
        x, y = array(task["x"]), array(task["y"])
        if y.ndim == 1:
            y = y[:, None]
        if x.ndim != 2 or y.shape != (len(x), 1) or len(x) < 4:
            raise ValueError(f"{label}/{name}: expected x[n,k], y[n,1], n >= 4")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"{label}/{name}: nonfinite task data")
        result.append((str(name), x, y))
    return result


def _normalization(train):
    # Statistics use source training observations only; no target codes,
    # target outcomes, validation data, or factor labels enter this operation.
    x = np.concatenate([t[1] for t in train]).astype(np.float64)
    y = np.concatenate([t[2] for t in train]).astype(np.float64)
    xmean, xstd = x.mean(0), x.std(0)
    if np.any(xstd < 1e-7):
        raise ValueError("Degenerate learned code coordinate in source training data")
    return {"x_mean": xmean.tolist(), "x_std": xstd.tolist(),
            "y_mean": float(y.mean()), "y_std": max(float(y.std()), 1e-7)}


def _standardize(tasks, stats, config):
    out = []
    for name, x, y in tasks:
        x = (x - np.asarray(stats["x_mean"])) / np.asarray(stats["x_std"])
        x = np.clip(x, -config.input_bound, config.input_bound)
        y = (y - stats["y_mean"]) / stats["y_std"]
        out.append((name, torch.tensor(x, dtype=torch.float32),
                    torch.tensor(y, dtype=torch.float32)))
    return out


def _source_episode(tasks, config, generator):
    episodes = []
    for name, x, y in tasks:
        indices = torch.randperm(len(x), generator=generator)
        ns = min(config.train_support_size, max(2, len(x) // 2))
        nq = min(config.train_query_size, len(x) - ns)
        support, query = indices[:ns], indices[ns:ns + nq]
        episodes.append((name, x[support], y[support], x[query], y[query]))
    return episodes


@torch.no_grad()
def _route(model, bank, x, y, topk=1, temperature=1.0):
    losses = (model(x, bank) - y).square().mean(0)
    count = min(topk, len(losses))
    values, indices = torch.topk(losses, count, largest=False, sorted=True)
    weights = torch.softmax(-(values - values[0]) / max(temperature, 1e-7), 0)
    return indices, weights, values


@torch.no_grad()
def _source_score(model, bank, episodes):
    losses = []
    for _, sx, sy, qx, qy in episodes:
        indices, _, _ = _route(model, bank, sx, sy)
        losses.append(float((model(qx, bank.subset(indices)) - qy).square().mean()))
    return float(np.mean(losses))


def _fit_library(train, val, bank, capacity, config, seed):
    generator = torch.Generator().manual_seed(seed + 700_001)
    # Fixed source episodes make all restart/checkpoint comparisons paired.
    train_episodes = _source_episode(train, config, generator)
    val_episodes = _source_episode(val or train, config, generator)
    best_model, best_score, restart_records = None, math.inf, []
    started = time.monotonic()
    for restart in range(config.restarts):
        model = BilinearLibrary(capacity, config, seed + 104_729 * restart)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        local_best = math.inf
        history, routed = [], None
        for step in range(config.steps + 1):
            if step % config.validate_every == 0 or step == config.steps:
                score = _source_score(model, bank, val_episodes)
                history.append({"step": step, "validation_query_mse": score})
                local_best = min(local_best, score)
                if score < best_score:
                    best_score, best_model = score, copy.deepcopy(model)
            if step == config.steps:
                break
            warm_steps = max(1, round(config.steps * config.warmup_fraction))
            soft = step < warm_steps
            progress = min(step / warm_steps, 1.0)
            temperature = config.temperature_start * (
                config.temperature_end / config.temperature_start) ** progress
            if routed is None or step % config.route_interval == 0 or step == warm_steps:
                routed = []
                for _, sx, sy, _, _ in train_episodes:
                    indices, weights, _ = _route(
                        model, bank, sx, sy,
                        config.soft_topk if soft else 1, temperature)
                    routed.append((bank.subset(indices), weights))
            optimizer.zero_grad()
            losses = []
            for (_, _, _, qx, qy), (active, weights) in zip(train_episodes, routed):
                losses.append(((model(qx, active) - qy).square().mean(0) * weights).sum())
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
        restart_records.append({"restart": restart, "best_validation_query_mse": local_best,
                                "history": history})
    if best_model is None:
        raise RuntimeError("No finite source fitting checkpoint")
    best_model.eval()
    for parameter in best_model.parameters():
        parameter.requires_grad_(False)
    return best_model, {
        "selected_validation_query_mse": best_score,
        "selection_data": "source validation support/query" if val else "source training support/query",
        "source_task_count": len(train),
        "optimizer_updates_per_restart": config.steps,
        "restarts": restart_records,
        "wall_seconds": time.monotonic() - started,
        "objective": "support-only finite routing; detached soft assignments during warmup, then hard routing; shared coefficients updated from source query loss",
    }


def _metrics(prediction, truth, scale):
    mse = float(np.mean(np.square(np.asarray(prediction) - np.asarray(truth))))
    variance = float(np.var(truth))
    return {"mse": mse * scale * scale,
            "normalized_mse": mse / max(variance, 1e-12),
            "r2": 1.0 - mse / max(variance, 1e-12)}


def _linear_predict(sx, sy, qx, constant=False):
    sx, sy, qx = sx.numpy(), sy.numpy(), qx.numpy()
    if constant:
        return np.full((len(qx), 1), sy.mean(), dtype=np.float32)
    a = np.column_stack([np.ones(len(sx)), sx]).astype(np.float64)
    b = np.column_stack([np.ones(len(qx)), qx]).astype(np.float64)
    penalty = np.eye(a.shape[1]) * 1e-5
    penalty[0, 0] = 0
    return b @ np.linalg.solve(a.T @ a + penalty, a.T @ sy)


@torch.no_grad()
def _evaluate(model, bank, tasks, config, seed, scale, *, controls=True):
    generator = torch.Generator().manual_seed(seed)
    by_support = {}
    single_bank = ProgramBank([p for p in bank.programs if p.calls <= 1])
    removed_banks = {
        op: ProgramBank([p for p in bank.programs
                        if p.calls == 0 or
                        (p.outer != op and (p.calls == 1 or p.inner != op))])
        for op in range(len(model.raw_coefficients))
    }
    for support_size in config.support_sizes:
        records = []
        for name, x, y in tasks:
            if support_size + config.query_size > len(x):
                raise ValueError(f"Task {name}: need {support_size + config.query_size} examples for disjoint support/query")
            for repeat in range(config.evaluation_repeats):
                indices = torch.randperm(len(x), generator=generator)
                support = indices[:support_size]
                query = indices[support_size:support_size + config.query_size]
                sx, sy, qx, qy = x[support], y[support], x[query], y[query]
                chosen, _, losses = _route(model, bank, sx, sy)
                prediction = model(qx, bank.subset(chosen)).numpy()
                record = {
                    "task": name, "repeat": repeat,
                    "support_size": support_size, "query_size": len(query),
                    "support_indices": support.tolist(), "query_indices": query.tolist(),
                    "support_mse": float(losses[0]) * scale * scale,
                    "program_index": int(chosen[0]),
                    "program": bank.programs[int(chosen[0])].describe(),
                    "reuse": _metrics(prediction, qy.numpy(), scale),
                }
                if controls:
                    one, _, _ = _route(model, single_bank, sx, sy)
                    record["one_call_frozen"] = _metrics(
                        model(qx, single_bank.subset(one)).numpy(), qy.numpy(), scale)
                    record["linear"] = _metrics(_linear_predict(sx, sy, qx), qy.numpy(), scale)
                    record["constant"] = _metrics(
                        _linear_predict(sx, sy, qx, True), qy.numpy(), scale)
                    for op, reduced_bank in removed_banks.items():
                        rerouted, _, _ = _route(model, reduced_bank, sx, sy)
                        record[f"remove_module_{op}"] = _metrics(
                            model(qx, reduced_bank.subset(rerouted)).numpy(), qy.numpy(), scale)
                records.append(record)
        by_support[str(support_size)] = {"tasks": records, "mean": _mean_metrics(records)}
    return by_support


def _mean_metrics(records):
    names = sorted({name for record in records for name, value in record.items()
                    if isinstance(value, dict) and "normalized_mse" in value})
    return {name: {metric: float(np.mean([r[name][metric] for r in records if name in r]))
                   for metric in ("mse", "normalized_mse", "r2")}
            for name in names if any(name in record for record in records)}


def _scratch_controls(evaluation, tasks, bank, capacity, config, seed, scale):
    task_map = {name: (x, y) for name, x, y in tasks}
    scratch_config = replace(config,
        steps=config.steps if config.scratch_steps is None else config.scratch_steps,
        restarts=config.restarts if config.scratch_restarts is None else config.scratch_restarts,
        train_support_size=max(config.support_sizes), train_query_size=max(config.support_sizes),
        fit_scratch=False, fit_shuffled=False)
    # Each target support is split for scratch checkpoint selection.  The query
    # set is never used by the scratch fitter or by its restart selection.
    for level, summary in evaluation.items():
        for i, record in enumerate(summary["tasks"]):
            x, y = task_map[record["task"]]
            support = torch.tensor(record["support_indices"])
            query = torch.tensor(record["query_indices"])
            train = [("support", x[support], y[support])]
            scratch, fitting = _fit_library(train, [], bank, capacity, scratch_config,
                                            seed + int(level) * 1009 + i * 9176)
            with torch.no_grad():
                chosen, _, _ = _route(scratch, bank, x[support], y[support])
                prediction = scratch(x[query], bank.subset(chosen)).numpy()
            record["scratch"] = _metrics(prediction, y[query].numpy(), scale)
            record["scratch_budget"] = {
                "optimizer_updates_per_restart": scratch_config.steps,
                "restarts": scratch_config.restarts,
                "observed_target_labels": len(support),
                "checkpoint_selection": fitting["selection_data"],
            }
        summary["mean"] = _mean_metrics(summary["tasks"])


def fit_reuse(train_tasks, val_tasks, test_tasks, capacity: int = 2, rng=0,
              config: ReuseConfig | None = None, **overrides) -> dict:
    """Fit source mechanisms and evaluate frozen support-only target routing.

    ``*_tasks`` are lists of exact ``{x, y}`` dictionaries, or mappings from
    opaque task IDs to those dictionaries.  Metadata keys are rejected, rather
    than silently ignored.  Every task must use the same frozen code width.
    ``rng`` is a seed or NumPy Generator; its sampled seed is returned.
    Configuration fields can be passed directly as keyword overrides.
    Returned values are JSON-serializable; no learned model is silently saved.
    """
    config = replace(config or ReuseConfig(), **overrides)
    if capacity < 1 or config.steps < 1 or config.restarts < 1:
        raise ValueError("Positive capacity, steps and restarts required")
    if (not config.support_sizes or min(config.support_sizes) < 4 or config.query_size < 1
            or config.route_interval < 1 or config.validate_every < 1
            or config.evaluation_repeats < 1 or config.soft_topk < 1):
        raise ValueError("Invalid support/query/optimization budget")
    seed = int(rng.integers(0, 2**30)) if isinstance(rng, np.random.Generator) else int(rng)
    train, val, test = (_tasks(data, label) for data, label in
                        ((train_tasks, "train"), (val_tasks, "validation"), (test_tasks, "test")))
    if not train or not test:
        raise ValueError("At least one source training task and target test task required")
    width = train[0][1].shape[1]
    if width < 3 or any(x.shape[1] != width for _, x, _ in train + val + test):
        raise ValueError("Common frozen code width >= 3 required")
    stats = _normalization(train)
    train, val, test = [_standardize(group, stats, config) for group in (train, val, test)]
    bank = ProgramBank(enumerate_programs(width, capacity, config.signed_programs))
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config.num_threads)
        model, fitting = _fit_library(train, val, bank, capacity, config, seed)
        frozen_hash = _model_digest(model)
        evaluation_seed = seed + 8_000_003
        evaluation = _evaluate(model, bank, test, config, evaluation_seed, stats["y_std"])
        if config.fit_scratch:
            _scratch_controls(evaluation, test, bank, capacity, config,
                              seed + 20_000_003, stats["y_std"])
        shuffled_info = None
        if config.fit_shuffled:
            generator = torch.Generator().manual_seed(seed + 30_000_017)
            shuffled_train = [(name, x, y[torch.randperm(len(y), generator=generator)])
                              for name, x, y in train]
            # Validation labels are independently shuffled too: intact source
            # validation must not rescue a library trained on broken pairs.
            shuffled_val = [(name, x, y[torch.randperm(len(y), generator=generator)])
                            for name, x, y in val]
            shuffled, shuffled_info = _fit_library(
                shuffled_train, shuffled_val, bank, capacity, config, seed + 40_000_037)
            shuffled_eval = _evaluate(shuffled, bank, test, config, evaluation_seed,
                                      stats["y_std"], controls=False)
            for level, summary in evaluation.items():
                for record, broken in zip(summary["tasks"], shuffled_eval[level]["tasks"]):
                    record["shuffled_library"] = broken["reuse"]
                summary["mean"] = _mean_metrics(summary["tasks"])
        if frozen_hash != _model_digest(model):
            raise RuntimeError("Library changed during target evaluation")
    finally:
        torch.set_num_threads(previous_threads)
    counts = {str(calls): sum(p.calls == calls for p in bank.programs) for calls in (0, 1, 2)}
    return {
        "seed": seed, "config": asdict(config), "code_width": width,
        "normalization": stats, "capacity": capacity,
        "hypothesis_class": {
            "mechanisms": "learned bounded scalar bilinear functions",
            "nonconstant_coefficient_unit_norm": True,
            "unit_convention_uses_labels": False,
            "binary_arity": 2, "maximum_calls": 2,
            "two_call_distinct_coordinates": True,
            "all_coordinate_permutations": True, "both_binary_tree_shapes": True,
            "leaf_and_root_sign_choices": config.signed_programs,
            "program_count": len(bank.programs), "programs_by_calls": counts,
            "routing_bits_upper_bound": math.ceil(math.log2(len(bank.programs))),
            "target_task_continuous_parameters": 0,
            "global_output_affine_parameters": 2,
        },
        "library": model.describe(), "fit": fitting,
        "test": evaluation, "shuffled_fit": shuffled_info,
        "audit": {
            "learner_input_keys": ["x", "y"],
            "normalization_data": "source training x/y only",
            "source_checkpoint_selection": fitting["selection_data"],
            "target_routing_data": "support x/y only",
            "target_query_labels_used_for_selection": False,
            "target_library_sha256_before": frozen_hash,
            "target_library_sha256_after": _model_digest(model),
            "encoder_updated": False,
            "scratch_budget_comparison": "same optimizer updates and restarts by default; source has multiple tasks and more labels, scratch has target support only",
        },
    }
