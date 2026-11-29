import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from blockwise.shared.config import Config
from blockwise.shared.objective import objective


ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def run_dir(root, cfg):
    return root / cfg.dataset / cfg.method / digest(asdict(cfg))


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


@cache
def source():
    files = git("ls-files", "--cached", "--others", "--exclude-standard", "--",
                "blockwise/*.py", "common/*.py").splitlines()
    contents = {name: (ROOT / name).read_bytes() for name in sorted(files)
                if (ROOT / name).is_file() and not Path(name).name.startswith("test_")}
    fingerprint = digest({k: hashlib.sha256(v).hexdigest() for k, v in contents.items()})
    return fingerprint, contents


def check_source(path):
    saved = json.loads((path / "environment.json").read_text())
    if saved["source_hash"] != source()[0]:
        raise ValueError(f"source differs from {path}; use its saved source.zip or a new output root")


def environment(cfg):
    info = {"commit": git("rev-parse", "HEAD"), "git_status": git("status", "--short"),
            "source_hash": source()[0], "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "started": timestamp()}
    for name in ("torchvision", "matplotlib", "scipy"):
        try:
            info[name] = version(name)
        except PackageNotFoundError:
            pass
    if torch.device(cfg.device).type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(cfg.device)
    return info


def make_task(cfg):
    torch.manual_seed(cfg.seed)
    if cfg.dataset == "laplace":
        from blockwise.exp1_contract.data import LaplaceTask
        task = LaplaceTask(cfg)
    else:
        from blockwise.exp2_cifar.data import CifarTask
        task = CifarTask(cfg)
    task.encoder.to(cfg.device)
    return task


def train(cfg, path):
    if (path / "final.pt").exists():
        check_source(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()  # An existing partial run must be inspected before retrying.
    write_json(path / "config.json", asdict(cfg))
    write_json(path / "environment.json", environment(cfg))
    with ZipFile(path / "source.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name, data in source()[1].items():
            archive.writestr(name, data)
    task = make_task(cfg)
    optimizer = torch.optim.Adam(task.encoder.parameters(), lr=cfg.lr)
    directions = torch.Generator(device=cfg.device).manual_seed(cfg.seed + 2000)
    batches = task.batches()
    cuda = torch.device(cfg.device).type == "cuda"
    step_limit = cfg.epochs * task.steps_per_epoch if task.steps_per_epoch else cfg.steps
    limit = cfg.seconds if cfg.budget == "time" else step_limit
    metrics = []
    step = 0
    elapsed = 0.0
    peak = 0
    next_mark = 1
    for_interval = 0
    sums = torch.zeros(2, device=cfg.device)
    task.encoder.train()
    while True:
        if cuda:
            torch.cuda.synchronize(cfg.device)
            torch.cuda.reset_peak_memory_stats(cfg.device)
        start = time.perf_counter()
        views = next(batches)
        optimizer.zero_grad(set_to_none=True)
        z = torch.stack([task.encoder(view.to(cfg.device)) for view in views])
        loss, alignment = objective(z, cfg, directions)
        loss.backward()
        optimizer.step()
        sums += torch.stack([loss.detach(), alignment.detach()])
        if cuda:
            torch.cuda.synchronize(cfg.device)
            peak = max(peak, torch.cuda.max_memory_allocated(cfg.device))
        elapsed += time.perf_counter() - start
        step += 1
        for_interval += 1
        progress = elapsed if cfg.budget == "time" else step
        if progress < limit * next_mark / cfg.checkpoints:
            continue

        final = progress >= limit
        task.encoder.eval()
        with torch.no_grad():
            validation, _ = task.evaluate("validation", detailed=final)
        mean_loss, mean_alignment = (sums / for_interval).tolist()
        mark = min(cfg.checkpoints, max(next_mark, int(progress * cfg.checkpoints / limit)))
        row = {"step": step, "checkpoint": mark,
               "epoch": step / task.steps_per_epoch if task.steps_per_epoch else None,
               "train_seconds": elapsed, "gpu_hours": elapsed / 3600 if cuda else None,
               "peak_gpu_bytes": peak if cuda else None, "loss": mean_loss,
               "alignment": mean_alignment, "timestamp": timestamp(), **validation}
        metrics.append(row)
        write_json(path / "validation.json", metrics)
        print(f"{path.name}  step={step}  loss={mean_loss:.4g}  seconds={elapsed:.1f}", flush=True)
        if final:
            torch.save(task.encoder.state_dict(), path / "final.tmp")
            (path / "final.tmp").replace(path / "final.pt")
            return
        next_mark = int(progress * cfg.checkpoints / limit) + 1
        sums.zero_()
        for_interval = 0
        task.encoder.train()


def test_selected(cfg, path):
    if (path / "test.json").exists():
        return
    task = make_task(cfg)
    task.encoder.load_state_dict(torch.load(path / "final.pt", map_location=cfg.device,
                                           weights_only=True))
    task.encoder.eval()
    with torch.no_grad():
        scores, covariance = task.evaluate("test", detailed=True)
    if covariance is not None and cfg.dim == 128:
        torch.save(covariance, path / "test_covariance.pt")
    write_json(path / "test.json", {"timestamp": timestamp(), **scores})


def cli(experiment, grid):
    parser = argparse.ArgumentParser(description=experiment)
    parser.add_argument("action", choices=("plan", "train", "test", "report"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    budgets = ("steps",) if experiment == "exp1_contract" else ("steps", "time")
    parser.add_argument("--budget", choices=budgets, default="steps")
    parser.add_argument("--dataset", choices=("laplace", "cifar100"))
    parser.add_argument("--index", type=int, help="train one numbered plan entry")
    parser.add_argument("--config", type=Path, help="replay one saved training configuration")
    parser.add_argument("--output", type=Path, default=ROOT / "blockwise" / experiment / "results")
    for name in ("device", "data_root", "workers", "epochs", "steps", "seconds", "batch_size",
                 "checkpoints", "eval_samples", "eval_projections", "projections"):
        parser.add_argument("--" + name.replace("_", "-"), type=type(getattr(Config("laplace"), name)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    overrides = {name: value for name, value in vars(args).items()
                 if name in Config.__dataclass_fields__ and value is not None and name != "dataset"}
    configs = [replace(base, seed=seed, **overrides) for base in grid()
               if args.dataset in (None, base.dataset) for seed in args.seeds]
    if args.config:
        if args.action != "train":
            parser.error("--config is for replaying a training run")
        configs = [Config(**json.loads(args.config.read_text()))]
        if configs[0].budget not in budgets:
            parser.error("Experiment 1 uses a fixed number of training steps")
    if not configs:
        parser.error("the experiment does not use this dataset")
    if args.index is not None and (args.action != "train" or not 0 <= args.index < len(configs)):
        parser.error("--index must name a valid training run")
    if args.action == "plan":
        for index, cfg in enumerate(configs):
            print(index, run_dir(args.output, cfg), json.dumps(asdict(cfg)))
    elif args.action == "train":
        for cfg in configs if args.index is None else [configs[args.index]]:
            train(cfg, run_dir(args.output, cfg))
    else:
        from blockwise.shared.report import select, report
        report_dir = args.output / "reports" / digest([asdict(c) for c in configs])
        report_dir.mkdir(parents=True, exist_ok=True)
        chosen = select(configs, args.output, report_dir, experiment)
        if args.action == "test":
            for cfg in chosen:
                test_selected(cfg, run_dir(args.output, cfg))
        else:
            report(chosen, args.output, report_dir, experiment)
