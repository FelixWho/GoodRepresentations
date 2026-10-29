"""Adaptive checks prompted by the campaign: N>d and large-d convergence."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
from pathlib import Path

from empirical_campaign import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("SIGReg/results/empirical_campaign"))
    parser.add_argument("--output", type=Path, default=Path("SIGReg/results/empirical_followups"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    parent = json.loads((args.parent/"plan.json").read_text())
    for name, expected_hash in parent["source_hashes"].items():
        actual = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if actual != expected_hash:
            raise RuntimeError(f"The parent campaign used different source: {name}")
    jobs = []
    for seed in range(3):
        for method in ["random", "spectral"]:
            job = copy.deepcopy(parent["plan"][0])
            job.update(id=f"batch_exceeds_dimension_{method}_seed{seed}",
                       group="batch_exceeds_dimension", method=method, seed=seed,
                       purpose="Collapse with N=2d, eliminating automatic minibatch rank deficiency")
            job["model"].update(d=32, r=16, n=64)
            job["options"].update(steps=8000)
            jobs.append(job)
        job = copy.deepcopy(parent["plan"][0])
        job.update(id=f"dimension_512_refined_random_seed{seed}",
                   group="dimension_512_refined", method="random", seed=seed,
                   purpose="Residual suppression at d=512: quadruple steps and reduce learning rate")
        job["model"].update(d=512, r=256, n=32)
        job["options"].update(steps=32000, lr=.001, log_every=2000)
        jobs.append(job)
    metadata = dict(plan=jobs, source_hashes=parent["source_hashes"], versions=parent["versions"],
                    rationale="Added after observing dimension-dependent residual variance and to test N>d explicitly")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/"plan.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise RuntimeError("Incompatible existing follow-up plan")
    manifest.write_text(json.dumps(metadata, indent=2)+"\n")
    failures = []
    print("Metrics: Vg/Vb are stronger/weaker per-factor variances (squared representation units); "
          "Vb/Vg is dimensionless; participation ratio counts effective covariance directions. "
          "Jr/Je are full expected random/spectral objectives (view-to-view MSE/4 + beta * "
          "batch-scaled Epps-Pulley statistic, beta=lambda/(1-lambda); lower is better). "
          "See SIGReg/docs/METRICS.md.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(execute, job, str(args.output), parent["source_hashes"]): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result(); f = result["final"]
                print(f"{result['id']}: Vg={f['variance_good']:.6g} Vb={f['variance_bad']:.6g} "
                      f"Vb/Vg={f['weak_to_good_ratio']:.6g} participation_ratio={f['effective_rank']:.2f} "
                      f"Jr={f['random_objective']:.6f} Je={f['spectral_objective']:.6f}", flush=True)
            except Exception as error:
                failures.append(dict(id=job["id"], error=repr(error)))
                print(f"FAILED {job['id']}: {error!r}", flush=True)
    (args.output/"last_execution.json").write_text(json.dumps(dict(failures=failures), indent=2)+"\n")
    if failures:
        raise SystemExit(f"{len(failures)} failed follow-ups")


if __name__ == "__main__":
    main()
