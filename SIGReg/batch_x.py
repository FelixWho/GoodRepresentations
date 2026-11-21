"""Minibatch-size sweep on one fixed shifted-X cloud; SGD and loss unchanged."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ablate_x import reference_module
from figure6 import diagnostics


@torch.no_grad()
def measure(x, directions, counts):
    xy = x[:, :2].double()
    centered = xy - xy.mean(0)
    return dict(
        **diagnostics(x, directions),
        centered_squared_correlation=torch.corrcoef(centered.square().T)[0, 1].item(),
        mean_squared_radius_over_d=x.double().square().mean().item(),
        plane_mean=xy.mean(0).tolist(),
        plane_variance=xy.var(0).tolist(),
        point_updates_mean=counts.double().mean().item(),
        point_updates_min=counts.min().item(),
        point_updates_max=counts.max().item(),
        total_point_updates=counts.sum().item(),
    )


def train(initial, batch_size, args, reference, eval_directions):
    x = initial.clone().requires_grad_()
    loss_fn = reference.Sketching(args.d, args.m, args.seed + 1)
    batch_rng = torch.Generator().manual_seed(args.seed + 3)
    optimizer = torch.optim.SGD([x], lr=args.lr)
    counts = torch.zeros(args.n, dtype=torch.long)
    exposure_step = args.exposure // batch_size
    exposure_samples, exposure_counts, history = None, None, []
    for step in range(1, args.steps + 1):
        # Independent RNGs keep projection draws identical across batch sizes.
        indices = None if batch_size == args.n else torch.randperm(args.n, generator=batch_rng)[:batch_size]
        batch = x if indices is None else x[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(batch)  # The Epps-Pulley prefactor is the actual batch size.
        if not torch.isfinite(loss):
            raise FloatingPointError(f"B={batch_size}, step={step}: nonfinite loss")
        loss.backward()
        optimizer.step()
        if indices is None:
            counts += 1
        else:
            counts[indices] += 1
        if step == exposure_step:
            exposure_samples = x.detach().clone()
            exposure_counts = counts.clone()
        if step % 1000 == 0 or step == args.steps:
            centered = x.detach()[:, :2] - x.detach()[:, :2].mean(0)
            history.append(dict(step=step,
                centered_squared_correlation=torch.corrcoef(centered.square().T)[0, 1].item()))
    after = x.detach()
    metrics = dict(
        equal_steps=measure(after, eval_directions, counts),
        equal_exposure=measure(exposure_samples, eval_directions, exposure_counts),
        equal_exposure_step=exposure_step,
        history=history,
    )
    samples = dict(before=initial, after=after, after_equal_exposure=exposure_samples,
                   counts=counts, equal_exposure_counts=exposure_counts)
    return samples, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1000])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--d", type=int, default=1024)
    parser.add_argument("--m", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shift", type=float, default=1.0)
    parser.add_argument("--exposure", type=int, default=320000)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results/local/x_batch_size")
    args = parser.parse_args()
    if args.n < 4 or args.d < 4 or args.m < 1 or args.steps < 1 or args.lr <= 0:
        parser.error("Require n >= 4, d >= 4, m >= 1, steps >= 1, lr > 0.")
    for b in args.batches:
        if not 1 <= b <= args.n or args.exposure % b or not 1 <= args.exposure // b <= args.steps:
            parser.error("Each batch size must divide exposure, fit the dataset, and reach exposure within steps.")
    torch.set_num_threads(2)
    reference = reference_module(args.source)
    initial = reference.draw_data(args.n, args.d, torch.Generator().manual_seed(args.seed))
    initial[:, :2] += args.shift
    rng = torch.Generator().manual_seed(args.seed + 2)
    a = torch.randn(args.d, 1024, generator=rng)
    a /= a.norm(dim=0)
    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for batch_size in args.batches:
        config = {k: v for k, v in vars(args).items() if k not in ("batches", "output")}
        config.update(source=str(args.source.resolve()), batch_size=batch_size)
        provenance = dict(config=config, source_sha256=source_hash, runner_sha256=runner_hash)
        directory = args.output / f"b{batch_size}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "metrics.json"
        if path.exists():
            saved = json.loads(path.read_text())
            assert all(saved[k] == v for k, v in provenance.items())
            print(f"B={batch_size}: already complete", flush=True)
            continue
        print(f"B={batch_size}: starting", flush=True)
        samples, metrics = train(initial, batch_size, args, reference, a)
        torch.save(samples, directory / "samples.pt")
        path.write_text(json.dumps(provenance | metrics, indent=2) + "\n")
        print(f"B={batch_size}:", {stage: {key: metrics[stage][key] for key in
              ("centered_squared_correlation", "plane_mmd2", "mean_squared_radius_over_d", "point_updates_mean")}
              for stage in ("equal_steps", "equal_exposure")}, flush=True)


if __name__ == "__main__":
    main()
