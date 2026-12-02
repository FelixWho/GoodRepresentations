"""Train on full-grid OU image pairs and measure squared movement on Shapes3D sweeps."""
import argparse
import fcntl
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from blockwise.exp2_cifar.data import ImageEncoder
from common.datasets.shapes3d.sweeps import PANEL_SEED, SWEEPS_PER_FACTOR, make_panels
from .evaluate import evaluate
from blockwise.shared.objective import objective
from common.datasets import shapes3d
from common.sigreg import DEFAULT_NUM_PROJECTIONS
from hypercube.coupled.core import load_model, losses, register, regularizer_weights, save_model, train_step, write_json


HYPERCUBE_METHODS = {"vertex": "M1", "continuous": "M2"}
DEFAULT_DIMS = {"blockwise": 64, "sigreg": 128, "vertex": 6, "continuous": 6}


@dataclass(frozen=True)
class Config:
    method: str
    dim: int
    block: int
    seed: int
    steps: int
    batch: int
    lr: float = 0.001
    projections: int = DEFAULT_NUM_PROJECTIONS
    weight: float = 0.05
    alignment_weight: float = 1.0

    def saved_settings(self):
        settings = asdict(self)
        # Existing checkpoints used unit weight for the hypercube alignment.
        if self.alignment_weight == 1.0:
            del settings["alignment_weight"]
        if self.method in HYPERCUBE_METHODS:
            del settings["weight"], settings["projections"]
            settings["weights"] = regularizer_weights(HYPERCUBE_METHODS[self.method])
        return settings


def training_batches(cfg, data, workers):
    epoch_steps = math.ceil(shapes3d.PAIRS_PER_EPOCH / cfg.batch)
    for epoch, start in enumerate(range(0, cfg.steps, epoch_steps)):
        count = min(shapes3d.PAIRS_PER_EPOCH, (cfg.steps - start) * cfg.batch)
        seed = 1000 + cfg.seed + epoch * shapes3d.EPOCH_SEED_STRIDE
        yield from shapes3d.full_grid_batches(data, count, cfg.batch, workers, seed)


def train(model, cfg, data, device, workers):
    rng = torch.Generator(device=device).manual_seed(cfg.seed + 3000)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    model.train()
    for step, views in enumerate(training_batches(cfg, data, workers), 1):
        z = model(views.to(device).flatten(0, 1)).reshape(2, views.size(1), cfg.dim)
        if cfg.method in ("blockwise", "sigreg"):
            total, _ = objective(z, cfg, rng)
        else:
            alignment, reg, _ = losses(z, HYPERCUBE_METHODS[cfg.method], rng, None, None)
            total = cfg.alignment_weight * alignment + reg
        train_step(total, model, optimizer, step)
        if step == 1 or step % 100 == 0 or step == cfg.steps:
            print(f"Step {step}/{cfg.steps}  loss {total.item():.5f}", flush=True)


def run(cfg, args, out):
    manifest = shapes3d.dataset_manifest(args.data)
    metadata = dict(experiment="shapes3d-factor-sweeps-full-grid-v2", config=cfg.saved_settings(), dataset=manifest,
                    training_support="full_grid", movement="mean_squared_displacement", factor_assignment="independent",
                    data_seed=cfg.seed + 1000, projection_seed=cfg.seed + 3000, epoch_seed_stride=shapes3d.EPOCH_SEED_STRIDE,
                    training_pair=shapes3d.TRAINING_PAIR, panel_seed=PANEL_SEED,
                    sweeps_per_factor_per_split=SWEEPS_PER_FACTOR)
    register(out, metadata)
    torch.manual_seed(cfg.seed)
    model = ImageEncoder(cfg.dim).to(args.device)
    checkpoint = out / "encoder.pt"
    panel_path = out / "sweeps.json"
    if checkpoint.exists():
        panels = json.loads(panel_path.read_text())
        panel_ids = np.unique([i for split in panels.values() for axis in split for sweep in axis for i in sweep])
        load_model(checkpoint, model, metadata)
    else:
        panels, panel_ids = make_panels()
        write_json(panel_path, panels)
        train(model, cfg, args.data, args.device, args.workers)
        save_model(checkpoint, model, metadata)
    evaluate(model, args.data, args.device, cfg.block, panels, panel_ids, out)
    print(f"Test response by block and factor: {out / 'test_response.csv'}", flush=True)


def main(default_output=Path(__file__).parent / "results"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=shapes3d.DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--method", choices=DEFAULT_DIMS, default="blockwise")
    parser.add_argument("--dim", type=int, help="Projector width (blockwise: 64, full SIGReg: 128, hypercube: 6)")
    parser.add_argument("--block-size", type=int, help="Blockwise SIGReg width (default: 8)")
    parser.add_argument("--sigreg-alignment", action="store_true",
                        help="Scale the hypercube alignment by 1/(4 × dim), matching SIGReg's centroid MSE")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, help="Override the 10-epoch budget (37,500 updates at batch size 128)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    blockwise = args.method == "blockwise"
    dim = args.dim if args.dim is not None else DEFAULT_DIMS[args.method]
    width = args.block_size if args.block_size is not None else (8 if blockwise else 1)
    if (args.steps is not None and args.steps < 1) or args.batch_size < 2 or args.workers < 0 or args.seed < 0:
        parser.error("Choose positive steps, batch size >= 2, and nonnegative workers and seed")
    if dim < 1 or width < 1 or dim % width:
        parser.error("Block size must be positive and divide the projector width")
    if blockwise and DEFAULT_NUM_PROJECTIONS % (dim // width):
        parser.error("The block count must divide the 256-slice budget")
    if not blockwise and width != 1:
        parser.error(f"The {args.method} experiment evaluates individual coordinates")
    if args.sigreg_alignment and args.method not in HYPERCUBE_METHODS:
        parser.error("--sigreg-alignment applies to vertex and continuous hypercubes")
    steps = args.steps or 10 * math.ceil(shapes3d.PAIRS_PER_EPOCH / args.batch_size)
    alignment_weight = 1 / (4 * dim) if args.sigreg_alignment else 1.0
    cfg = Config(args.method, dim, width, args.seed, steps, args.batch_size, alignment_weight=alignment_weight)
    run_name = f"{cfg.method}-d{dim}-b{width}"
    if args.sigreg_alignment:
        run_name += "-sigreg-alignment"
    out = args.output / run_name / f"seed-{cfg.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is already running in {out}")
        run(cfg, args, out)


if __name__ == "__main__":
    main()
