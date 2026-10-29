"""Reproducible empirical stress tests, with paired seeds and explicit controls.

The plan is saved before training. Runs are resumed only when their complete
configuration and objective/trainer source hashes match. No result filtering.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
from types import SimpleNamespace

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(key, "1")

import numpy as np
import scipy
import torch

from objective import Model, certificate, optimize_two_variances
from sigreg_full_matrix import train


def plan():
    defaults = dict(steps=8000, slices=64, lr=.003, min_lr_ratio=.01,
                    optimizer="adam", momentum=.9, initialization="orthogonal",
                    rotate_input=False, device="cpu", double=False, threads=1,
                    loss_mode="empirical", log_every=500, log_directions=1024,
                    eval_directions=65536)
    jobs = []

    def add(group, purpose, model=None, seeds=range(3), methods=("random", "spectral"), **options):
        setting = Model(**(model or dict(d=128, r=64, n=32)))
        for seed in seeds:
            for method in methods:
                jobs.append(dict(id=f"{group}_{method}_seed{seed}", group=group, purpose=purpose,
                                 model=asdict(setting), method=method, seed=seed,
                                 options={**defaults, **options}))

    add("anchor", "Ten paired seeds, longer training and lower learning rate", seeds=range(10), steps=12000)
    for d in [32, 64, 256, 512]:
        add(f"dimension_{d}", "Vary dimension at fixed N=32", dict(d=d, r=d//2, n=32))
    for d, n in [(64, 16), (256, 64)]:
        add(f"ratio_d{d}", "Hold N/d=1/4 while changing dimension", dict(d=d, r=d//2, n=n))
    add("certified_n8", "Both separation certificates hold", dict(d=128, r=64, n=8))
    for n in [512, 1024]:
        add(f"batch_{n}", "Preservation control with larger batch", dict(d=64, r=32, n=n), steps=6000)
    add("strong_weight", "Preservation control with stronger SIGReg", dict(d=128, r=64, n=32, lam=.6))
    add("equal_correlations", "No preferred factor group when view correlations match",
        dict(d=128, r=64, n=32, rho_good=.6, rho_bad=.6))
    add("rotated_input", "Train in a dense rotated observation basis", rotate_input=True)
    add("gaussian_init", "Dense Gaussian initialization instead of orthogonal", initialization="gaussian")
    add("spectral_warm_start", "Start at the full-rank spectral optimum", initialization="spectral", steps=12000)
    for slices in [16, 256, 1024]:
        add(f"slices_{slices}", "Vary fresh training directions", methods=("random",), slices=slices)
    add("sgd", "Optimizer control: momentum SGD", optimizer="sgd", lr=.1, steps=16000)
    add("expected_double", "Integrate out batches; float64 and 1024 fresh directions",
        loss_mode="expected", double=True, slices=1024, steps=12000)
    add("long_training", "Check continued convergence with 48000 steps", steps=48000)
    return jobs


def execute(job, output, source_hashes):
    torch.set_num_threads(job["options"]["threads"])
    torch.use_deterministic_algorithms(True)
    target = Path(output)/job["id"]
    json_file, weights_file = target.with_suffix(".json"), target.with_suffix(".npz")
    if json_file.exists():
        old = json.loads(json_file.read_text())
        if old["job"] != job or old["source_hashes"] != source_hashes or not weights_file.exists():
            raise RuntimeError(f"Refusing incompatible resume: {job['id']}")
        return dict(id=job["id"], reused=True, final=old["final"], seconds=old["seconds"])
    model = Model(**job["model"])
    matrix, run = train(model, job["method"], job["seed"], SimpleNamespace(**job["options"]))
    run.update(job=job, source_hashes=source_hashes, certificate=certificate(model))
    np.savez_compressed(weights_file, W=matrix)
    json_file.write_text(json.dumps(run, indent=2, allow_nan=False)+"\n")
    return dict(id=job["id"], reused=False, final=run["final"], seconds=run["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("SIGReg/results/empirical_campaign"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--groups", nargs="+")
    args = parser.parse_args()
    jobs = plan()
    if args.groups:
        known = {job["group"] for job in jobs}
        unknown = set(args.groups)-known
        if unknown:
            parser.error(f"Unknown groups: {unknown}. Available: {sorted(known)}")
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ["objective.py", "sigreg_full_matrix.py"]}
    metadata = dict(plan=jobs, source_hashes=sources,
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, torch=torch.__version__))
    manifest = args.output/"plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise RuntimeError("Use a fresh output directory for a changed plan or source.")
    manifest.write_text(json.dumps(metadata, indent=2)+"\n")
    selected = [job for job in jobs if not args.groups or job["group"] in args.groups]
    print(f"Plan: {len(jobs)} runs; executing/resuming {len(selected)} with {args.workers} workers.", flush=True)
    print("Metrics: Vb is weaker-factor variance (squared representation units); Vb/Vg is a dimensionless ratio; "
          "participation ratio counts effective covariance directions. Jr/Je are full expected random/spectral "
          "objectives: view-to-view MSE/4 + [lambda/(1-lambda)] * batch-scaled Epps-Pulley statistic "
          "(lower is better for the loss). See SIGReg/docs/METRICS.md.", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, job, str(args.output), sources): job for job in selected}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                f = result["final"]
                print(f"{result['id']}: Vb/Vg={f['weak_to_good_ratio']:.5g}, "
                      f"Vb={f['variance_bad']:.5g}, participation_ratio={f['effective_rank']:.2f}, "
                      f"Jr={f['random_objective']:.6f}, Je={f['spectral_objective']:.6f}, "
                      f"{result['seconds']:.1f}s" + (" [reused]" if result["reused"] else ""), flush=True)
            except Exception as error:
                failures.append(dict(id=job["id"], error=repr(error)))
                print(f"FAILED {job['id']}: {error!r}", flush=True)
    (args.output/"last_execution.json").write_text(json.dumps(
        dict(selected=[job["id"] for job in selected], failures=failures), indent=2)+"\n")
    if failures:
        raise SystemExit(f"{len(failures)} failed runs; see last_execution.json")


if __name__ == "__main__":
    main()
