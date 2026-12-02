"""Train and evaluate a ten-epoch CIFAR-10 or Gaussian Shapes3D experiment."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from blockwise.exp2_cifar.data import ImageEncoder
from common.datasets import shapes3d
from common.datasets.shapes3d.sweeps import PANEL_SEED, SWEEPS_PER_FACTOR
from hypercube.coupled import shapes
from hypercube.coupled.core import register, write_json
from hypercube.coupled.images import cifar_metrics, cifar_training_data, image_forward, shape_metrics
from hypercube.shared.report import table
from .objectives import CIFAR_BLOCK_SIZES, METHODS, Objective, settings


DATASETS = ("cifar10", "shapes3d")
DEFAULT_OUTPUT = Path(__file__).parent / "results"
NEAR_COLLAPSE_STD = 1e-3


def configuration(dataset, method, data, workers):
    cifar = dataset == "cifar10"
    dim = 32 if cifar else 6
    cfg = dict(
        protocol="five-regularizers-v1", dataset=dataset, method=method, dim=dim,
        seed=0, data_seed=1000, epoch_seed_stride=shapes3d.EPOCH_SEED_STRIDE if not cifar else 10000, subset_seed=2000,
        projection_seed=3000, reference_seed=3000, workers=workers, epochs=10,
        images_per_epoch=50_000 if cifar else shapes3d.PAIRS_PER_EPOCH, batch_size=128, drop_last=False,
        optimizer="Adam", lr=0.001, weight_decay=0.0, schedule="constant", dtype="float32",
        architecture="cifar_stem_resnet18+linear512_relu_linear", image_size=32 if cifar else 64,
        base="quarter_next_view_mse" if method == "block_local_proxy" else "view_to_centroid_mse",
        weight=0.05, regularizer=settings(method, dim),
        training_views=("archived_cifar10_two_crops" if cifar else "full_grid_ou"),
        source=dict(dataset="CIFAR10", train=50000, test=10000) if cifar else shapes3d.dataset_manifest(data),
    )
    if not cifar:
        cfg.update(protocol="shapes3d-full-grid-ou-v2", training_pair=dict(shapes3d.TRAINING_PAIR),
                   movement="mean_squared_displacement", factor_assignment="independent",
                   panel_seed=PANEL_SEED, sweeps_per_factor_per_split=SWEEPS_PER_FACTOR)
    return cfg


def epoch_batches(data, cfg, epoch):
    seed = cfg["data_seed"] + epoch * cfg["epoch_seed_stride"]
    if cfg["dataset"] == "shapes3d":
        yield from shapes3d.full_grid_batches(data, cfg["images_per_epoch"], cfg["batch_size"], cfg["workers"], seed)
        return
    indices = np.random.default_rng(seed).permutation(len(data))
    if cfg["workers"] == 0:
        # torchvision transforms run on the main process's CPU RNG.
        torch.default_generator.manual_seed(seed)
    loader = DataLoader(data, batch_size=cfg["batch_size"], sampler=indices, num_workers=cfg["workers"],
                        generator=torch.Generator().manual_seed(seed))
    for views, _ in loader:
        yield torch.stack(views)


def finite(tensors):
    return torch.stack([t.detach().isfinite().all() for t in tensors]).all().item()


class TrainingFailure(FloatingPointError):
    def __init__(self, reason, epoch, step, last_completed):
        super().__init__(f"{reason} at epoch {epoch}, step {step}")
        self.metrics = dict(status="nonfinite", error=str(self), failed_epoch=epoch, failed_step=step,
                            epochs=last_completed["epoch"] if last_completed else 0)
        if last_completed:
            for key in ("base_loss", "regularizer_loss", "coordinate_std", "mean_coordinate_std"):
                self.metrics[key] = last_completed[key]
            self.metrics["coordinate_std_source"] = "last_completed_training_batch"


def train(model, objective, data, cfg, device, out):
    parameters = [*model.parameters(), *objective.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rngs = (torch.Generator().manual_seed(cfg["subset_seed"]),
            torch.Generator(device=device).manual_seed(cfg["projection_seed"]),
            torch.Generator(device=device).manual_seed(cfg["reference_seed"]))
    history = []
    write_json(out / "training.json", history)
    step = 0
    for epoch in range(1, cfg["epochs"] + 1):
        sums = torch.zeros(2, dtype=torch.float64, device=device)
        seen = 0
        try:
            for views in epoch_batches(data, cfg, epoch - 1):
                step += 1
                z = image_forward(model, views.to(device)).float()
                base, reg = objective(z, *rngs)
                loss = base + cfg["weight"] * reg
                if not loss.isfinite().item():
                    raise FloatingPointError("Nonfinite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not finite(p.grad for p in parameters if p.grad is not None):
                    raise FloatingPointError("Nonfinite gradient")
                optimizer.step()
                if not finite(parameters):
                    raise FloatingPointError("Nonfinite parameter")
                moments = (tensor for state in optimizer.state.values() for name, tensor in state.items()
                           if name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"))
                if not finite(moments):
                    raise FloatingPointError("Nonfinite Adam moment")
                if cfg["method"] == "conditional":
                    objective.conditional.project_parameters()
                seen += z.size(1)
                sums += torch.stack((base.detach(), reg.detach())).double() * z.size(1)
            if seen != cfg["images_per_epoch"]:
                raise ValueError(f"Epoch produced {seen} samples, expected {cfg['images_per_epoch']}")
            base_mean, reg_mean = (sums / seen).tolist()
            std = z.detach().std(dim=1, unbiased=False).mean(0).cpu()
            if not finite(model.buffers()) or not std.isfinite().all().item():
                raise FloatingPointError("Nonfinite encoder statistics")
        except FloatingPointError as error:
            raise TrainingFailure(error, epoch, step, history[-1] if history else None) from error
        row = dict(epoch=epoch, step=step, samples=seen, base_loss=base_mean, regularizer_loss=reg_mean,
                   coordinate_std=std.tolist(), mean_coordinate_std=std.mean().item())
        history.append(row)
        write_json(out / "training.json", history)
        print(f"Epoch {epoch}/{cfg['epochs']}  base={base_mean:.5g}  regularizer={reg_mean:.5g}", flush=True)
    return history[-1]


def update_summary(root):
    # Multiple GPUs may complete different methods at the same time.
    with (root / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        columns = ("dataset", "method", "seed", "epochs", "dim", "status", "training_views", "base_loss", "regularizer_loss",
                   "mean_coordinate_std", "linear_top1", "knn20", "projection_top1", "projection_knn20",
                   "selectivity", "mean_ordered_coordinate_r2", "mean_ordered_linear_r2", "coordinate_shape",
                   "seen_arithmetic_accuracy", "seen_swap_accuracy", "coordinate_std_source",
                   "failed_epoch", "failed_step", "error")
        rows = []
        for path in sorted(root.glob("*/*/seed-0/metrics.json")):
            record = json.loads(path.read_text())
            rows.append({key: record.get(key) for key in columns})
        tmp = root / "summary.tmp"
        table(tmp, rows)
        tmp.replace(root / "summary.csv")


def run(cfg, data, device, root):
    dataset, method, dim = cfg["dataset"], cfg["method"], cfg["dim"]
    out = root / dataset / method / "seed-0"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register(out, cfg)
        torch.manual_seed(cfg["seed"])
        model = ImageEncoder(dim).to(device)
        objective = Objective(method, dim, cfg["regularizer"]).to(device)
        checkpoint = out / f"epoch-{cfg['epochs']}.pt"
        record = dict(dataset=dataset, method=method, seed=cfg["seed"], dim=dim, training_views=cfg["training_views"])
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["config"] != cfg or state["final"]["epoch"] != cfg["epochs"]:
                raise ValueError(f"Checkpoint configuration or epoch differs in {out}")
            model.load_state_dict(state["encoder"])
            objective.load_state_dict(state["objective"])
            final = state["final"]
        else:
            dataset_views = cifar_training_data(data) if dataset == "cifar10" else data
            try:
                final = train(model, objective, dataset_views, cfg, device, out)
            except TrainingFailure as error:
                write_json(out / "metrics.json", dict(record, **error.metrics))
                update_summary(root)
                raise
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(config=cfg, encoder=model.state_dict(), objective=objective.state_dict(), final=final), tmp)
            tmp.replace(checkpoint)
        model.eval()
        if dataset == "cifar10":
            metrics = cifar_metrics(model, data, device, cfg["workers"], projection_knn=True, include_coordinate_std=True)
            std_source = "cifar10_test"
        else:
            write_json(out / "evaluation_plan.json", shapes.evaluation_plan("A", shared_sweeps=True))
            metrics = shape_metrics(model, data, device, "A", out, include_coordinate_std=True, squared_sweeps=True)
            std_source = "shapes3d_probe_test"
        std = metrics["coordinate_std"]
        if not np.isfinite(std).all():
            raise FloatingPointError("Nonfinite frozen projector spread")
        status = "completed"
        if max(std) == 0:
            status = "collapsed"
        elif max(std) <= NEAR_COLLAPSE_STD:
            status = "near_collapse"
        record.update(epochs=final["epoch"], base_loss=final["base_loss"], regularizer_loss=final["regularizer_loss"],
                      mean_coordinate_std=float(np.mean(std)), coordinate_std_source=std_source,
                      near_collapse_std_threshold=NEAR_COLLAPSE_STD, status=status, **metrics)
        write_json(out / "metrics.json", record)
        update_summary(root)
        print(out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("method", choices=(*METHODS, *CIFAR_BLOCK_SIZES))
    parser.add_argument("--data", type=Path, help="CIFAR-10 data root or prepared Shapes3D directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.dataset == "shapes3d" and args.method in CIFAR_BLOCK_SIZES:
        parser.error("Use experiments.shapes3d_sweeps.run for blockwise Shapes3D")
    data = args.data or (Path("data") if args.dataset == "cifar10" else shapes3d.DEFAULT_ROOT)
    cfg = configuration(args.dataset, args.method, data, args.workers)
    run(cfg, data, args.device, args.output)


if __name__ == "__main__":
    main()
