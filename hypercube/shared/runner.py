import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from hypercube.shared.evaluation import evaluate
from hypercube.shared.model import distribution_loss, encoder, local_loss, neighbors, observations


ROOT = Path(__file__).resolve().parents[2]


def train(setting, seed, steps, batch, device, output, commit):
    config = dict(**asdict(setting), seed=seed, steps=steps, batch=batch, lr=0.003,
                  device=device, commit=commit, torch_version=str(torch.__version__))
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    folder = output / "runs" / key
    result = folder / "result.json"
    if result.exists():
        return json.loads(result.read_text())

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    states, clean, noise = observations(setting.geometry, seed)
    graph = neighbors(setting.graph, clean, states, setting.corruption, seed)
    edges = graph.nonzero().to(device)
    clean = clean.to(device)
    model = encoder(setting.width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    data_rng = torch.Generator(device=device).manual_seed(seed + 1000)
    proj_rng = torch.Generator(device=device).manual_seed(seed + 2000)
    history = []
    elapsed = 0.
    started = datetime.now(timezone.utc).isoformat()
    for step in range(1, steps + 1):
        if step == 1 or (step-1) % max(1, steps//4) == 0:
            if clean.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
        ids = torch.randint(len(clean), (batch,), device=device, generator=data_rng)
        samples = clean[ids]
        augmented = samples + noise * torch.randn(2, batch, 32, device=device, generator=data_rng)
        z = model(augmented)
        align = (z[0]-z[1]).square().sum(-1).mean()
        loss = align + distribution_loss(z, setting, proj_rng)
        if setting.mu:
            loss = loss + setting.mu * local_loss(model(clean), edges, setting.distance)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps//4) == 0 or step == steps:
            if clean.is_cuda:
                torch.cuda.synchronize()
            elapsed += perf_counter()-start
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite objective at step {step}: {config}")
            model.eval()
            metrics, _ = evaluate(model, states, clean, noise, graph, seed+3000, final=False)
            history.append(dict(step=step, seconds=elapsed, loss=loss.item(), **metrics))
            model.train()

    model.eval()
    metrics, detail = evaluate(model, states, clean, noise, graph, seed+4000, final=True)
    record = dict(config=config, run=key, started=started, seconds=elapsed, history=history,
                  metrics=metrics, details=detail)
    torch.save(model.state_dict(), folder / "encoder.pt")
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(result)
    print(f"{key} {setting.geometry} {setting.method} {setting.graph} seed={seed} {elapsed:.2f}s", flush=True)
    return record


def cli(experiment, grid):
    parser = argparse.ArgumentParser(description=experiment)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "hypercube/results")
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use positive steps and batch size and distinct seeds")
    runs = [(s, seed) for s in grid() for seed in args.seeds]
    if args.action == "plan":
        print(f"{len(runs)} models, {args.steps} updates each")
        for setting in grid():
            print(setting)
        return
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    records = [train(s, seed, args.steps, args.batch, args.device, args.output, commit) for s, seed in runs]
    from hypercube.shared.report import report
    report(records, args.output / experiment)
