"""Train and evaluate the four paired continuous-factor configurations."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import torch

from hypercube.exp3_continuous.data import DATASET, INPUTS, load_mixing, mixing_digest, sample_views
from hypercube.exp3_continuous.objective import BASELINES, COV_WEIGHT, METHODS, UNIFORM_WEIGHT, make_encoder, regularizer
from hypercube.exp3_continuous.run import score_checkpoint
from hypercube.exp2_factorization.factor_response import RESULTS


def train(method, seed, mixing, steps, device):
    torch.manual_seed(seed)
    model = make_encoder(method).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    data_rng = torch.Generator().manual_seed(seed + 1000)
    proj_rng = torch.Generator(device=device).manual_seed(seed + 2000)
    for _ in range(steps):
        _, views = sample_views(mixing, 128, data_rng)
        z = model(views.to(device))
        alignment = (z[0] - z[1]).square().sum(-1).mean()
        loss = alignment + regularizer(z, method, proj_rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss) or not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError(f"Nonfinite training result for {method}, seed {seed}")
    return model.cpu()


def run_suite(inputs, output, seeds, steps, device):
    from hypercube.shared.report import table

    keys = ("mean_coordinate_r2", "mean_linear_r2", "alignment", "alignment_unit_variance")
    rows = []
    for seed in seeds:
        mixing = load_mixing(seed, inputs)
        for method in METHODS:
            out = output / method / f"seed-{seed}"
            out.mkdir(parents=True, exist_ok=True)
            path = out / "encoder.pt"
            metadata = dict(dataset=DATASET, method=method, seed=seed, steps=steps, batch=128,
                            lr=0.003, device=device, torch_version=str(torch.__version__),
                            protocol_version=1, mixing_sha256=mixing_digest(mixing))
            if method in BASELINES:
                metadata["strength"] = BASELINES[method].strength
            else:
                metadata.update(uniform_weight=UNIFORM_WEIGHT, covariance_weight=COV_WEIGHT)
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if saved["metadata"] != metadata:
                    raise ValueError(f"Existing checkpoint settings differ: {path}")
            else:
                model = train(method, seed, mixing, steps, device)
                temp = path.with_suffix(".tmp")
                torch.save(dict(metadata=metadata, model=model.state_dict()), temp)
                temp.replace(path)
            metrics = score_checkpoint(path, seed, mixing, out)
            row = dict(seed=seed, method=method)
            for key in keys:
                row[key] = metrics[key]
            rows.append(row)
            print(f"{method} seed {seed}: coordinate R² {row['mean_coordinate_r2']:.4f}", flush=True)
    table(output / "per_seed.csv", rows)
    summary = []
    for method in METHODS:
        trials = [r for r in rows if r["method"] == method]
        group = dict(method=method, seeds=len(seeds))
        for key in keys:
            values = [r[key] for r in trials]
            group[key] = mean(values)
            group[key + "_sd"] = stdev(values) if len(values) > 1 else None
        summary.append(group)
    table(output / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--output", type=Path, default=RESULTS / "continuous")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive steps and distinct seeds")
    run_suite(args.inputs, args.output, args.seeds, args.steps, args.device)
