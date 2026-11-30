import argparse
import json
import math
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision.models import resnet18
from torchvision.ops import MLP

from blockwise.exp3_imagenet100.data import dataset, loader
from blockwise.exp3_imagenet100.evaluate import evaluate
from common.sigreg import sigreg


@dataclass(frozen=True)
class Config:
    method: str
    seed: int
    workers: int
    epochs: int = 100
    batch_size: int = 128
    dim: int = 128
    block: int = 8
    projections: int = 256
    weight: float = 0.05
    lr: float = 5e-4
    weight_decay: float = 5e-4


def objective(z, cfg, rng):
    width = cfg.dim if cfg.method == "full" else cfg.block
    blocks = cfg.dim // width
    if cfg.dim % width or cfg.projections % blocks:
        raise ValueError("Block width and projection budget must divide evenly")
    alignment = (z - z.mean(0)).square().mean()
    reg = sigreg(z, cfg.projections // blocks, block_size=width, generator=rng)
    return alignment + cfg.weight * reg, alignment, reg


def lr_at(step, steps_per_epoch, cfg):
    if step < steps_per_epoch:
        return cfg.lr * (0.01 + 0.99 * step / steps_per_epoch)
    progress = (step - steps_per_epoch) / ((cfg.epochs - 1) * steps_per_epoch - 1)
    cosine = (1 + math.cos(math.pi * progress)) / 2
    return cfg.lr * (0.001 + 0.999 * cosine)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def epoch_history(output, metadata, checkpoint=None):
    """Recover an interrupted epoch-log write from the matching checkpoint."""
    path = output / "epochs.json"
    logged = json.loads(path.read_text()) if path.exists() else []
    if checkpoint is None:
        final_epoch = metadata["config"]["epochs"]
        if len(logged) == final_epoch and logged[-1]["epoch"] == final_epoch:
            return logged
        checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
        if len(checkpoint["epochs"]) != final_epoch or checkpoint["epochs"][-1]["epoch"] != final_epoch:
            raise ValueError(f"Expected a completed checkpoint in {output}")
    if checkpoint["metadata"] != metadata:
        raise ValueError(f"Checkpoint configuration or source differs in {output}")
    history = checkpoint["epochs"]
    if logged and len(logged) == len(history) and logged[-1]["epoch"] == history[-1]["epoch"]:
        return logged  # The log also includes time spent saving the checkpoint.
    write_json(path, history)
    return history


def run(cfg, root, output, benchmark):
    torch.manual_seed(cfg.seed)
    backbone = resnet18(weights=None)
    backbone.fc = nn.Identity()
    head = MLP(512, [2048, 2048, cfg.dim], norm_layer=nn.BatchNorm1d)
    model = nn.Sequential(backbone, head).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batches = loader(dataset(root, "train", pretrain=True), cfg, training=True)
    nsteps = len(batches)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = dict(config=asdict(cfg), commit=commit, torch=str(torch.__version__),
                    torchvision=torchvision.__version__, gpu=torch.cuda.get_device_name(),
                    steps_per_epoch=nsteps)
    output.mkdir(parents=True, exist_ok=True)
    ckpt = output / "checkpoint.pt"
    history = []
    epoch_log = output / "epochs.json"
    if not benchmark and (output / "metrics.json").exists():
        if json.loads((output / "config.json").read_text()) != metadata:
            raise ValueError("Completed run configuration or source differs")
        if ckpt.exists():
            epoch_history(output, metadata)
        print(f"Already evaluated {output}", flush=True)
        return
    if not benchmark and ckpt.exists():
        saved = torch.load(ckpt, map_location="cuda", weights_only=True)
        history = epoch_history(output, metadata, saved)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        del saved
    write_json(output / "config.json", metadata)
    for epoch in range(len(history), 1 if benchmark else cfg.epochs):
        epoch_seed = cfg.seed * cfg.epochs + epoch
        batches.generator.manual_seed(epoch_seed)
        rng = torch.Generator(device="cuda").manual_seed(epoch_seed)
        sums = torch.zeros(3, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        count = benchmark + 8 if benchmark else nsteps
        iterator = iter(batches)
        for step in range(count):
            if benchmark and step == 8:
                torch.cuda.synchronize()
                timed_start = time.perf_counter()
            views = next(iterator)
            images = torch.cat([view.cuda(non_blocking=True) for view in views])
            images = images.to(dtype=torch.float32, memory_format=torch.channels_last)
            images.div_(255).sub_(mean).div_(std)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(images).reshape(2, cfg.batch_size, cfg.dim)
            loss, align, reg = objective(z.float(), cfg, rng)
            optimizer.param_groups[0]["lr"] = lr_at(epoch * nsteps + step, nsteps, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if benchmark and step == 0:
                if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
                    raise ValueError("Nonfinite or missing GPU gradient")
            optimizer.step()
            sums += torch.stack((loss, align, reg)).detach()
        torch.cuda.synchronize()
        end = time.perf_counter()
        loss, align, reg = (sums / count).tolist()
        if not all(math.isfinite(x) for x in (loss, align, reg)):
            raise ValueError("Nonfinite training metrics")
        row = dict(epoch=epoch + 1, steps=count, loss=loss, alignment=align, regularizer=reg,
                   seconds=end - start, seconds_per_step=(end - start) / count,
                   peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30)
        if benchmark:
            row["timed_steps"] = benchmark
            row["images_per_sec"] = benchmark * cfg.batch_size / (end - timed_start)
            write_json(output / "benchmark.json", row)
            print(json.dumps(row), flush=True)
            return
        del iterator
        history.append(row)
        snapshot = dict(metadata=metadata, epochs=history, model=model.state_dict(),
                        optimizer=optimizer.state_dict())
        temp = ckpt.with_suffix(".tmp")
        torch.save(snapshot, temp)
        temp.replace(ckpt)
        row["wall_seconds"] = time.perf_counter() - start
        write_json(epoch_log, history)
        print(json.dumps(row), flush=True)
    metrics = evaluate(backbone, root, cfg)
    metrics["training_hours"] = sum(row.get("wall_seconds", row["seconds"]) for row in history) / 3600
    metrics["seconds_per_step"] = statistics.mean(row["seconds_per_step"] for row in history)
    metrics["peak_memory_gib"] = max(row["peak_memory_gib"] for row in history)
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


def report(root, seeds):
    table = ["| Method | Linear top-1 (%) | kNN@20 (%) | Training (h) |",
             "| --- | ---: | ---: | ---: |"]
    for method in ("full", "blockwise"):
        runs = [json.loads((root / f"{method}-{s}" / "metrics.json").read_text()) for s in seeds]
        cells = []
        for key in ("linear_top1_pct", "knn20_pct", "training_hours"):
            values = [r[key] for r in runs]
            cell = f"{statistics.mean(values):.2f}"
            if len(values) > 1:
                cell += f" ± {statistics.stdev(values):.2f}"
            cells.append(cell)
        table.append("| " + " | ".join([method, *cells]) + " |")
    summary = f"Seeds: {', '.join(map(str, seeds))}\n\n" + "\n".join(table) + "\n"
    (root / "report.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["benchmark", "train", "report"])
    parser.add_argument("--data", type=Path, default=Path("data/imagenet100"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("seeds must be distinct")
    if args.stage == "report":
        report(args.output, args.seeds)
    else:
        for seed in args.seeds:
            for method in ("full", "blockwise"):
                name = f"{method}-{seed}"
                root = args.output / "benchmark" if args.stage == "benchmark" else args.output
                run(Config(method, seed, args.workers), args.data, root / name,
                    64 if args.stage == "benchmark" else 0)
