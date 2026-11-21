"""Unrestricted linear encoders, empirical per-view SIGReg, population evaluation.

Run from the repository root, e.g.:
  python SIGReg/sigreg_full_matrix.py --d 128 --batch-sizes 32 --seeds 0 1 2
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import torch

from objective import EppsPulley, Model, certificate, evaluate_matrix, optimize_two_variances


def torch_quadrature(n, device, dtype):
    ep = EppsPulley(n)
    return tuple(torch.as_tensor(x, device=device, dtype=dtype)
                 for x in (ep.t, ep.phi, ep.weights))


def empirical_sigreg(z, directions, quadrature):
    """z has shape (views, independent objects, d); never pool paired views."""
    t, phi, weights = quadrature
    phase = (z @ directions).unsqueeze(-1) * t
    error = (phase.cos().mean(dim=1)-phi).square() + phase.sin().mean(dim=1).square()
    return z.shape[1] * (error @ weights).mean()


def expected_ep(v, n, quadrature):
    t, phi, weights = quadrature
    cf = torch.exp(-v.unsqueeze(-1) * t.square() / 2)
    return (weights * (n*(cf-phi).square() + 1-cf.square())).sum(dim=-1)


def sample_views(model, generator, device, dtype):
    rho = torch.full((model.d,), model.rho_bad, device=device, dtype=dtype)
    rho[:model.r] = model.rho_good
    shared = torch.randn(model.n, model.d, generator=generator, device=device, dtype=dtype)
    noise = torch.randn(2, model.n, model.d, generator=generator, device=device, dtype=dtype)
    return rho.sqrt()*shared + (1-rho).sqrt()*noise


def sample_directions(w, method, slices, generator):
    with torch.no_grad():
        if method == "random":
            a = torch.randn(w.shape[0], slices, generator=generator,
                            device=w.device, dtype=w.dtype)
            return a / a.norm(dim=0, keepdim=True)
        # These are eigenvectors of the known population covariance, not of a batch.
        _, eigenvectors = torch.linalg.eigh(w @ w.T)
        indices = torch.randint(w.shape[0], (slices,), generator=generator, device=w.device)
        return eigenvectors[:, indices]


def train(model, method, seed, args):
    device = torch.device(args.device)
    dtype = torch.float64 if args.double else torch.float32
    init_rng = torch.Generator(device=device).manual_seed(seed)
    batch_rng = torch.Generator(device=device).manual_seed(10000+seed)
    slice_rng = torch.Generator(device=device).manual_seed(20000+seed)
    initial = torch.randn(model.d, model.d, generator=init_rng, device=device, dtype=dtype)
    if args.initialization == "gaussian":
        initial /= model.d**0.5
    else:
        initial, _ = torch.linalg.qr(initial)
    rotation = None
    if args.rotate_input:
        rotation_rng = torch.Generator(device=device).manual_seed(50000+seed)
        rotation, _ = torch.linalg.qr(torch.randn(model.d, model.d, generator=rotation_rng,
                                                 device=device, dtype=dtype))
    if args.initialization == "spectral":
        optimum = optimize_two_variances(model, "spectral")
        scale = torch.full((model.d,), optimum["s_bad"]**.5, device=device, dtype=dtype)
        scale[:model.r] = optimum["s_good"]**.5
        initial *= scale
        if rotation is not None:
            initial = initial @ rotation.T
    # All entries remain free parameters, including for the spectral warm start.
    w = torch.nn.Parameter(initial)
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam([w], lr=args.lr, weight_decay=0)
    else:
        optimizer = torch.optim.SGD([w], lr=args.lr, momentum=args.momentum, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.lr*args.min_lr_ratio)
    quadrature = torch_quadrature(model.n, device, dtype)
    costs = torch.full((model.d,), float(model.costs[1]), device=device, dtype=dtype)
    costs[:model.r] = float(model.costs[0])
    history, window = [], []
    start = time.monotonic()
    for step in range(args.steps+1):
        if step == 0 or step % args.log_every == 0 or step == args.steps:
            factor_w = w if rotation is None else w @ rotation
            metrics = evaluate_matrix(factor_w.detach().cpu().double().numpy(), model,
                                      args.log_directions, seed=30000+seed)
            metrics.pop("eigenvalues")
            metrics["step"] = step
            metrics["learning_rate"] = optimizer.param_groups[0]["lr"]
            if window:
                means = np.mean(window, axis=0)
                metrics.update(train_alignment=float(means[0]),
                               train_regularizer=float(means[1]),
                               train_objective=float(means[2]))
            history.append(metrics)
            window = []
        if step == args.steps:
            break
        optimizer.zero_grad()
        if args.loss_mode == "empirical":
            views = sample_views(model, batch_rng, device, dtype)
            if rotation is not None:
                views = views @ rotation.T
            z = views @ w.T
            alignment = (z[0]-z[1]).square().mean()/4
            directions = sample_directions(w, method, args.slices, slice_rng)
            regularizer = empirical_sigreg(z, directions, quadrature)
        else:
            factor_w = w if rotation is None else w @ rotation
            alignment = (factor_w.square().sum(dim=0)*costs).sum()/model.d
            if method == "spectral":
                eigenvalues = torch.linalg.eigvalsh(w @ w.T).clamp_min(0)
                regularizer = expected_ep(eigenvalues, model.n, quadrature).mean()
            else:
                directions = sample_directions(w, method, args.slices, slice_rng)
                variances = (w.T @ directions).square().sum(dim=0)
                regularizer = expected_ep(variances, model.n, quadrature).mean()
        loss = alignment + model.beta*regularizer
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}, {method}, seed {seed}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        window.append([alignment.item(), regularizer.item(), loss.item()])
    factor_w = w if rotation is None else w @ rotation
    matrix = factor_w.detach().cpu().double().numpy()
    final = evaluate_matrix(matrix, model, args.eval_directions, seed=40000+seed)
    return matrix, dict(model=asdict(model), method=method, seed=seed,
                        loss_mode=args.loss_mode, checkpoint_basis="latent",
                        input_rotation_seed=50000+seed if args.rotate_input else None,
                        seconds=time.monotonic()-start,
                        final=final, history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--r", type=int)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", choices=["random", "spectral"],
                        default=["random", "spectral"])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--slices", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--initialization", choices=["orthogonal", "gaussian", "spectral"], default="orthogonal")
    parser.add_argument("--rotate-input", action="store_true")
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--rho-good", type=float, default=0.6)
    parser.add_argument("--rho-bad", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--double", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--loss-mode", choices=["empirical", "expected"], default="empirical")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--log-directions", type=int, default=2048)
    parser.add_argument("--eval-directions", type=int, default=32768)
    parser.add_argument("--output", type=Path, default=Path("SIGReg/results/full_matrix"))
    args = parser.parse_args()
    if min(args.steps, args.slices, args.threads, args.log_every) <= 0 or args.lr <= 0:
        parser.error("steps, slices, threads, log-every and lr must be positive")
    if min(args.log_directions, args.eval_directions) < 2:
        parser.error("At least two evaluation directions are required")
    if not 0 <= args.min_lr_ratio <= 1 or not 0 <= args.momentum < 1:
        parser.error("Require 0 <= min-lr-ratio <= 1 and 0 <= momentum < 1")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if (args.output / "manifest.json").exists():
        raise FileExistsError("Choose a fresh --output directory; an experiment manifest already exists")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, torch=torch.__version__),
                    runs=[], benchmarks=[])
    for n in args.batch_sizes:
        model = Model(args.d, args.r if args.r is not None else args.d//2,
                      n, args.lam, args.rho_good, args.rho_bad)
        manifest["benchmarks"].append(dict(model=asdict(model), certificate=certificate(model),
            restricted={method: optimize_two_variances(model, method) for method in args.methods}))
        for seed in args.seeds:
            for method in args.methods:
                stem = f"{args.loss_mode}_{method}_d{model.d}_n{n}_seed{seed}"
                if (args.output / f"{stem}.json").exists():
                    raise FileExistsError(f"Choose a fresh --output directory: {stem} already exists")
                matrix, run = train(model, method, seed, args)
                np.savez_compressed(args.output / f"{stem}.npz", W=matrix)
                (args.output / f"{stem}.json").write_text(json.dumps(run, indent=2)+"\n")
                manifest["runs"].append(f"{stem}.json")
                (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
                f = run["final"]
                print(f"{stem}: Vg={f['variance_good']:.4f} Vb={f['variance_bad']:.4f} "
                      f"rank={f['effective_rank']:.2f} "
                      f"Jrandom={f['random_objective']:.6f} +/- {f['random_objective_se']:.6f} "
                      f"Jspectral={f['spectral_objective']:.6f}", flush=True)


if __name__ == "__main__":
    main()
