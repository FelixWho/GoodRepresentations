"""GRADING-ONLY upper bound: supply true factors to the reuse engine.

This deliberately violates the main method's image-only interface and is saved
separately. It localizes perception error; it is never end-to-end evidence.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import numpy as np
import torch
from image_reuse_engine import fit_reuse


def run_one(path, seed):
    path = Path(path)
    torch.set_num_threads(1)
    with np.load(path/"grading_only.npz") as g, np.load(path/"observations.npz") as d:
        tasks = [{f"task_{j:02d}": dict(x=g[f"source_{j:02d}_{split}_factors"],
                    y=d[f"source_{j:02d}_{split}_outcomes"]) for j in range(6)} for split in ("train", "val")]
        targets = {f"task_{j:02d}": dict(x=g[f"target_{j:02d}_evaluation_factors"],
                    y=d[f"target_{j:02d}_evaluation_outcomes"]) for j in range(6)}
    result = fit_reuse(*tasks, targets, capacity=2, rng=seed+60000,
                       steps=600, restarts=3, support_sizes=(32, 128), query_size=512,
                       fit_scratch=False, fit_shuffled=False, num_threads=1)
    result.update(seed=seed, role="oracle-factor diagnostic ONLY, not the image method",
                  factors_supplied=True, image_encoder_used=False,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (path/f"oracle_factor_reuse_seed{seed}.json").write_text(json.dumps(result, indent=2))
    print("Oracle-only", seed, {n: r["mean"]["reuse"]["normalized_mse"] for n, r in result["test"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shutil.copy2(__file__, args.output/"sources"/Path(__file__).name)
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(run_one, args.output, seed) for seed in (0, 1, 2)]
        for job in as_completed(jobs): job.result()
