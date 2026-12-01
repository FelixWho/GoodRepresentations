"""Train on OU image pairs and measure frozen block responses on reserved Shapes3D scenes."""
import argparse
import fcntl
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from blockwise.exp2_cifar.data import ImageEncoder
from .evaluate import PANEL_SEED, SWEEPS_PER_FACTOR, evaluate, make_panels
from blockwise.shared.objective import objective
from common.datasets import shapes3d
from common.sigreg import DEFAULT_NUM_PROJECTIONS
from hypercube.coupled.core import load_model, losses, register, regularizer_weights, save_model, train_step, write_json


HYPERCUBE_METHODS = {"vertex": "M1", "continuous": "M2"}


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

    def saved_settings(self):
        settings = asdict(self)
        if self.method in HYPERCUBE_METHODS:
            del settings["weight"], settings["projections"]
            settings["weights"] = regularizer_weights(HYPERCUBE_METHODS[self.method])
        return settings


def train(model, cfg, data, device, workers, reserved):
    pairs = shapes3d.gaussian_pair_ids(cfg.steps * cfg.batch, "A",
                                       np.random.default_rng(cfg.seed + 1000), excluded_ids=reserved)
    loader = DataLoader(shapes3d.ShapeImages(data, pairs), batch_size=cfg.batch, num_workers=workers)
    rng = torch.Generator(device=device).manual_seed(cfg.seed + 2000)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    model.train()
    for step, pair in enumerate(loader, 1):
        views = torch.stack(pair).to(device)
        z = model(views.flatten(0, 1)).reshape(2, cfg.batch, cfg.dim)
        if cfg.method in ("blockwise", "sigreg"):
            total, _ = objective(z, cfg, rng)
        else:
            alignment, reg, _ = losses(z, HYPERCUBE_METHODS[cfg.method], rng, None, None)
            total = alignment + reg
        train_step(total, model, optimizer, step)
        if step == 1 or step % 100 == 0 or step == cfg.steps:
            print(f"Step {step}/{cfg.steps}  loss {total.item():.5f}", flush=True)


def run(cfg, args, out):
    manifest = shapes3d.dataset_manifest(args.data)
    metadata = dict(experiment="shapes3d-factor-sweeps-v1", config=cfg.saved_settings(), dataset=manifest,
                    training_pair=shapes3d.TRAINING_PAIR, panel_seed=PANEL_SEED,
                    sweeps_per_factor_per_split=SWEEPS_PER_FACTOR)
    register(out, metadata)
    torch.manual_seed(cfg.seed)
    model = ImageEncoder(cfg.dim).to(args.device)
    checkpoint = out / "encoder.pt"
    panel_path = out / "sweeps.json"
    if checkpoint.exists():
        panels = json.loads(panel_path.read_text())
        reserved = np.unique([i for split in panels.values() for axis in split for sweep in axis for i in sweep])
        load_model(checkpoint, model, metadata)
    else:
        panels, reserved = make_panels()
        write_json(panel_path, panels)
        train(model, cfg, args.data, args.device, args.workers, reserved)
        save_model(checkpoint, model, metadata)
    evaluate(model, args.data, args.device, cfg.block, panels, reserved, out)
    print(f"Held-out response by block and factor: {out / 'test_response.csv'}", flush=True)


def main(default_output=Path(__file__).parent / "results"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=shapes3d.DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--method", choices=("blockwise", "sigreg", "vertex", "continuous"), default="blockwise")
    parser.add_argument("--dim", type=int, help="Projector width (full or blockwise SIGReg: 128, hypercube: 6)")
    parser.add_argument("--block-size", type=int, help="Blockwise SIGReg width (default: 8)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=56_250,
                        help="Optimizer updates (default: 56,250, or 15 nominal epochs at batch size 128)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    blockwise = args.method == "blockwise"
    dim = args.dim if args.dim is not None else (128 if args.method in ("blockwise", "sigreg") else 6)
    width = args.block_size if args.block_size is not None else (8 if blockwise else 1)
    if args.steps < 1 or args.batch_size < 2 or args.workers < 0 or args.seed < 0:
        parser.error("Choose positive steps, batch size >= 2, and nonnegative workers and seed")
    if dim < 1 or width < 1 or dim % width:
        parser.error("Block size must be positive and divide the projector width")
    if blockwise and DEFAULT_NUM_PROJECTIONS % (dim // width):
        parser.error("The block count must divide the 256-slice budget")
    if not blockwise and width != 1:
        parser.error(f"The {args.method} experiment evaluates individual coordinates")
    cfg = Config(args.method, dim, width, args.seed, args.steps, args.batch_size)
    out = args.output / f"{cfg.method}-d{dim}-b{width}" / f"seed-{cfg.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is already running in {out}")
        run(cfg, args, out)


if __name__ == "__main__":
    main()
