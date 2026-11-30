"""Evaluate the saved width-128 Experiment 1 encoders on their joint distribution."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import torch

from blockwise.exp1_contract.data import LaplaceTask
from blockwise.exp1_contract.metrics import gaussian_errors
from blockwise.shared.config import Config


@torch.inference_mode()
def evaluate(root, output):
    paths = []
    for path in sorted((root / "laplace").glob("*/*/final.pt")):
        cfg = Config(**json.loads(path.with_name("config.json").read_text()))
        if (cfg.dim == 128 and cfg.block == 8 and cfg.budget == "steps"
                and cfg.method in ("full", "block")):
            paths.append((path, cfg))
    if not paths:
        raise ValueError("no width-128 fixed-step Experiment 1 checkpoints found")
    base = paths[0][1]
    task = LaplaceTask(base)
    task.encoder.to(base.device).eval()
    rows = []
    for panel, n, seed in (("original_test", base.eval_samples, base.split_seed + 20000),
                           ("fresh", 4096, base.split_seed + 40000)):
        views = task.views(n, torch.Generator().manual_seed(seed))
        def scores(z):
            rng = torch.Generator().manual_seed(seed + 129)
            return gaussian_errors(z, 128, 512, rng)

        reference = torch.randn(n, 128, generator=torch.Generator().manual_seed(seed + 1))
        floor = scores(reference)
        for path, cfg in paths:
            if replace(cfg, method=base.method, weight=base.weight, seed=base.seed) != base:
                raise ValueError(f"incompatible training configurations: {path}")
            task.encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            z, other = [task.encoder(view.to(cfg.device)).cpu() for view in views]
            alignment = (z - other).square().mean().item() / 4
            test_path = path.with_name("test.json")
            if panel == "original_test" and test_path.exists():
                saved = json.loads(test_path.read_text())["heldout_alignment"]
                if abs(alignment - saved) > 1e-5:
                    raise ValueError(f"original held-out alignment differs: {alignment} vs {saved}")
            rows.append(dict(panel=panel, n=n, method=cfg.method, weight=cfg.weight,
                             seed=cfg.seed, checkpoint=path.parent.name, alignment=alignment,
                             **scores(z), **{"gaussian_" + k: v for k, v in floor.items()}))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    evaluate(args.results_root, args.output_csv)
