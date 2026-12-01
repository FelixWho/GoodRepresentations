"""Train the 15-epoch image comparison and evaluate its two frozen checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from blockwise.exp2_cifar.data import ImageEncoder
from hypercube.coupled import shapes
from hypercube.coupled.core import BASE, load_model, losses, parameters, provenance, register, save_model, train_step, write_json
from hypercube.coupled.images import DOMAINS, batch_stream, evaluate_checkpoint, image_forward

EPOCHS = 15
BATCH = 128
CHECKPOINTS = ("7.5", "15")


def epoch_size(domain):
    if domain == "cifar10":
        return 50000
    total = math.prod(shapes.SIZES)
    if domain == "shapes-B":
        return total * (len(shapes.PAIRS) - len(shapes.HOLDOUT)) // len(shapes.PAIRS)
    return total


def training(domain, method, seed, data, out, cfg, device):
    torch.manual_seed(seed)
    model = ImageEncoder(cfg["dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    proj = torch.Generator(device=device).manual_seed(2000 + seed)
    noise = torch.Generator(device=device).manual_seed(5000 + seed)
    resume = out / "resume.pt"
    log = []
    first = 0
    seconds = 0.0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        proj.set_state(state["proj"])
        noise.set_state(state["noise"])
        first, seconds, log = state["epochs"], state["seconds"], state["log"]
        del state

    size = cfg["images_per_epoch"]
    steps = math.ceil(size / BATCH)
    start = perf_counter()
    for epoch in range(first, EPOCHS):
        # Every epoch has its own reproducible sampler and augmentation stream.
        stream = batch_stream(domain, data, seed + 10000 * epoch, steps, BATCH,
                              cfg["workers"], count=size)
        seen = 0
        for i, views in enumerate(stream, 1):
            prev = epoch * size + seen
            seen += views.size(1)
            step = epoch * steps + i
            z = image_forward(model, views.to(device))
            align, reg, diff = losses(z, method, proj, noise, cfg["diffusion"])
            train_step(align + reg + diff, model, optimizer, step)
            milestone = next((label for label in CHECKPOINTS
                              if prev < float(label) * size <= epoch * size + seen), None)
            if step == 1 or step % 100 == 0 or i == steps or milestone:
                row = dict(step=step, samples=epoch * size + seen, epoch=(epoch * size + seen) / size,
                           alignment=align.item(), regularizer=reg.item(), diffusion=diff.item(),
                           coordinate_std=z.detach().std(1).mean().item(),
                           seconds=seconds + perf_counter() - start)
                log.append(row)
            if milestone:
                folder = out / ("epoch-" + milestone)
                checkpoint_cfg = dict(cfg, checkpoint_epoch=milestone, checkpoint_step=step,
                                      checkpoint_samples=row["samples"])
                register(folder, checkpoint_cfg)
                write_json(folder / "training.json", log)
                save_model(folder / "encoder.pt", model, checkpoint_cfg)
        if seen != size:
            raise ValueError(f"Epoch produced {seen} images, expected {size}")
        write_json(out / "training.json", log)
        print(f"Epoch {epoch + 1}/{EPOCHS}, step {step}, alignment {row['alignment']:.5g}", flush=True)
        if epoch + 1 < EPOCHS:
            temp = resume.with_suffix(".tmp")
            torch.save(dict(config=cfg, epochs=epoch + 1, seconds=log[-1]["seconds"], log=log,
                            model=model.state_dict(), optimizer=optimizer.state_dict(),
                            proj=proj.get_state(), noise=noise.get_state()), temp)
            temp.replace(resume)


def run(domain, method, seed, data, root, device):
    out = root / "results" / domain / method / f"seed-{seed}"
    settings = parameters(method, root / "pilots" / f"pilot-{domain}.json", domain)
    dataset = (dict(dataset="CIFAR10", train=50000, test=10000) if domain == "cifar10"
               else shapes.dataset_manifest(data))
    cfg = dict(domain=domain, method=method, seed=seed, dataset=dataset, dim=128 if domain=="cifar10" else 6,
               epochs=EPOCHS, images_per_epoch=epoch_size(domain), batch=BATCH, workers=4, lr=0.001,
               optimizer="Adam", diffusion=settings, data_seed=1000+seed, epoch_seed_stride=10000,
               projections_seed=2000+seed, noise_seed=5000+seed, checkpoint_epochs=list(CHECKPOINTS),
               **provenance(method))
    if domain.startswith("shapes-"):
        cfg["training_pair"] = shapes.TRAINING_PAIR
    cfg = json.loads(json.dumps(cfg))
    register(out, cfg)
    folders = [out / ("epoch-" + label) for label in CHECKPOINTS]
    if not all((f / "encoder.pt").exists() for f in folders):
        training(domain, method, seed, data, out, cfg, device)
    for label, folder in zip(CHECKPOINTS, folders):
        checkpoint_cfg = json.loads((folder / "config.json").read_text())
        if checkpoint_cfg["checkpoint_epoch"] != label or any(checkpoint_cfg[k] != v for k,v in cfg.items()):
            raise ValueError("Checkpoint metadata mismatch")
        if not (folder / "metrics.json").exists():
            model = ImageEncoder(cfg["dim"]).to(device)
            load_model(folder / "encoder.pt", model, checkpoint_cfg)
            if domain != "cifar10":
                write_json(folder / "evaluation_plan.json", shapes.evaluation_plan(domain[-1]))
            row = json.loads((folder / "training.json").read_text())[-1]
            if row["step"] != checkpoint_cfg["checkpoint_step"]:
                raise ValueError("Checkpoint and training log disagree")
            evaluate_checkpoint(model, domain, method, data, device, cfg["workers"], folder, row)
        metrics = json.loads((folder / "metrics.json").read_text())
        required = (["linear_top1", "knn20", "projection_top1"] if domain == "cifar10" else
                    ["mean_ordered_linear_r2", "mean_ordered_coordinate_r2", "selectivity",
                     "scale_straightness", "seen_arithmetic_accuracy"])
        if domain == "shapes-B":
            required.append("unseen_arithmetic_accuracy")
        if any(k not in metrics for k in required) or any(v is not None and not math.isfinite(v) for v in metrics.values()):
            raise ValueError(f"Incomplete or nonfinite evaluation in {folder}")
    (out / "resume.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("method", choices=BASE)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    scope = args.root / "scope.json"
    if scope.exists() and not os.environ.get("GR_SCOPED_WORKER"):
        if os.environ.get("RUNPOD_POD_ID") in json.loads(scope.read_text()).get("legacy_pods", {}):
            from hypercube.coupled.worker import adopt_legacy_claim
            adopt_legacy_claim(args.root, args.domain, args.method, args.seed, args.data)
    run(args.domain, args.method, args.seed, args.data, args.root, args.device)

