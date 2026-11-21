"""Run the corrected, matched-budget reuse stage on prepared frozen codes.

This runner never prepares data, trains perception, or opens grading artifacts.
It reads only the public outcome archive, frozen codes, and public manifests.
Each basis uses 600 source updates x 3 restarts and 600 scratch updates x 3
restarts.  Target splits are paired between DSReg and unrotated codes.  A
completed run is resumed only when its configuration, source hashes, frozen
input hashes, functional checkpoint, and support/query audit all match.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from image_reuse_engine import ReuseConfig, fit_reuse


BASES = ("dsreg", "unrotated")
MANIFEST_NAME = "frozen_reuse_manifest.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def corrected_config(basis: str) -> ReuseConfig:
    if basis not in BASES:
        raise ValueError(f"Unknown frozen code basis: {basis}")
    return ReuseConfig(
        steps=600, restarts=3, support_sizes=(32, 128), query_size=512,
        fit_scratch=True, fit_shuffled=basis == "dsreg",
        scratch_steps=600, scratch_restarts=3, num_threads=1,
    )


def public_archive(path: Path) -> Path:
    # Existing prepared experiments call this public artifact observations.npz.
    explicit = path / "public_observations.npz"
    if explicit.exists():
        return explicit
    fallback = path / "observations.npz"
    if not fallback.exists():
        raise FileNotFoundError("Missing public_observations.npz / observations.npz")
    return fallback


def split_digest(result: dict) -> str:
    rows = []
    for level, summary in sorted(result["test"].items(), key=lambda item: int(item[0])):
        for record in summary["tasks"]:
            support, query = record["support_indices"], record["query_indices"]
            if len(support) != int(level) or len(query) != 512:
                raise ValueError("Unexpected target support/query budget")
            if (len(set(support)) != len(support) or len(set(query)) != len(query)
                    or set(support).intersection(query)):
                raise ValueError("Target support/query rows must be distinct and disjoint")
            rows.append(dict(support_size=int(level), task=record["task"],
                             repeat=record["repeat"], support=support, query=query))
    return hashlib.sha256(canonical(rows).encode()).hexdigest()


def _check_hashes(path: Path, expected: dict[str, str]) -> None:
    for filename, digest in expected.items():
        actual = sha(path / filename)
        if actual != digest:
            raise RuntimeError(f"Frozen input changed: {filename}")


def _source_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {name: sha(here / name) for name in
            (Path(__file__).name, "image_reuse_engine.py")}


def _check_sources(expected: dict[str, str]) -> None:
    if _source_hashes() != expected:
        raise RuntimeError("Reuse runner/engine source changed after manifest creation")


def _load_tasks(path: Path, seed: int, basis: str, archive_name: str,
                source_count: int, target_count: int):
    with np.load(path / f"codes_seed{seed}.npz", allow_pickle=False) as codes, \
            np.load(path / archive_name, allow_pickle=False) as data:
        sources = []
        for split in ("train", "val"):
            sources.append({
                f"task_{index:02d}": {
                    "x": codes[f"source_{index:02d}_{split}_{basis}"],
                    "y": data[f"source_{index:02d}_{split}_outcomes"],
                }
                for index in range(source_count)
            })
        targets = {
            f"task_{index:02d}": {
                "x": codes[f"target_{index:02d}_evaluation_{basis}"],
                "y": data[f"target_{index:02d}_evaluation_outcomes"],
            }
            for index in range(target_count)
        }
    # Coordinate order comes directly from the frozen code archive.  No factor
    # labels, coordinate matching, sorting, signs, or rotations are applied.
    return sources[0], sources[1], targets


def _validate_result(result: dict, contract: dict, path: Path) -> None:
    if canonical(result.get("config")) != canonical(contract["config"]):
        raise RuntimeError("Completed result has a different reuse/scratch budget")
    if result.get("runner_contract") != contract:
        raise RuntimeError("Completed result has different frozen inputs or source provenance")
    if result.get("basis") != contract["basis"] or result.get("seed") != contract["seed"]:
        raise RuntimeError("Completed result has a different seed/basis")
    if set(result["test"]) != {"32", "128"}:
        raise RuntimeError("Completed result has different target support sizes")
    required = {"reuse", "one_call_frozen", "remove_module_0", "remove_module_1",
                "linear", "constant", "scratch"}
    if contract["basis"] == "dsreg":
        required.add("shuffled_library")
    for summary in result["test"].values():
        if len(summary["tasks"]) != contract["target_tasks"]:
            raise RuntimeError("Completed result is missing target tasks")
        for record in summary["tasks"]:
            if not required.issubset(record):
                raise RuntimeError("Completed result is missing requested controls")
            budget = record["scratch_budget"]
            if budget["optimizer_updates_per_restart"] != 600 or budget["restarts"] != 3:
                raise RuntimeError("Completed result does not use matched scratch budget")
    if result["target_split_sha256"] != split_digest(result):
        raise RuntimeError("Completed result target split audit changed")
    audit = result["audit"]
    if (audit["target_query_labels_used_for_selection"]
            or audit["encoder_updated"]
            or audit["target_library_sha256_before"] != audit["target_library_sha256_after"]):
        raise RuntimeError("Completed result failed the frozen support-only audit")
    checkpoint = result["functional_library_checkpoint"]
    if sha(path / checkpoint["filename"]) != checkpoint["sha256"]:
        raise RuntimeError("Completed functional library checkpoint changed")


def _save_functional_checkpoint(path: Path, result: dict, contract: dict) -> dict:
    filename = f"reuse_seed{contract['seed']}_{contract['basis']}_library.pt"
    destination = path / filename
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    library = result["library"]
    # Effective coefficients and affine calibration determine frozen inference
    # completely.  This is an inference checkpoint, not an optimizer-resume
    # checkpoint: unidentifiable raw coefficient magnitudes are unnecessary.
    payload = {
        "format": "frozen_scalar_bilinear_library_v1",
        "coefficients": torch.tensor(library["coefficients"], dtype=torch.float32),
        "output_scale": torch.tensor(library["output_scale"], dtype=torch.float32),
        "output_bias": torch.tensor(library["output_bias"], dtype=torch.float32),
        "normalization": result["normalization"],
        "code_width": result["code_width"],
        "capacity": result["capacity"],
        "hypothesis_class": result["hypothesis_class"],
        "config": result["config"],
        "library_raw_state_sha256": library["sha256"],
        "runner_contract": contract,
        "source_checkpoint_selection": result["fit"]["selection_data"],
        "target_continuous_adaptation_parameters": 0,
    }
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return dict(filename=filename, sha256=sha(destination), format=payload["format"])


def reuse_one(path_string: str, contract: dict) -> dict:
    path = Path(path_string)
    seed, basis = contract["seed"], contract["basis"]
    name = f"reuse_seed{seed}_{basis}"
    result_path = path / f"{name}.json"
    _check_sources(contract["source_sha256"])
    _check_hashes(path, contract["input_sha256"])
    if result_path.exists():
        result = json.loads(result_path.read_text())
        _validate_result(result, contract, path)
        print(f"Reuse seed{seed} {basis}: resumed validated complete result", flush=True)
        return dict(seed=seed, basis=basis, result=result_path.name,
                    result_sha256=sha(result_path), target_split_sha256=result["target_split_sha256"],
                    resumed=True)
    torch.set_num_threads(1)
    started = time.monotonic()
    train, val, targets = _load_tasks(
        path, seed, basis, contract["public_archive"],
        contract["source_tasks"], contract["target_tasks"])
    result = fit_reuse(train, val, targets, capacity=2, rng=seed + 60000,
                       config=corrected_config(basis))
    _check_sources(contract["source_sha256"])
    _check_hashes(path, contract["input_sha256"])
    result.update(
        learner_seed=result["seed"], seed=seed, basis=basis,
        runner_contract=contract,
        perception_checkpoint_sha256=contract["input_sha256"][f"perception_seed{seed}.pt"],
        code_sha256=contract["input_sha256"][f"codes_seed{seed}.npz"],
        public_observations_sha256=contract["input_sha256"][contract["public_archive"]],
        frozen_perception_unchanged=True,
        input_data="frozen learned whole-image codes and scalar public observed outcomes only",
        slot_order="unchanged from frozen code archive; no privileged matching or calibration",
        elapsed_seconds=time.monotonic() - started,
    )
    result["target_split_sha256"] = split_digest(result)
    result["functional_library_checkpoint"] = _save_functional_checkpoint(path, result, contract)
    _validate_result(result, contract, path)
    atomic_json(result_path, result)
    print(f"Reuse seed{seed} {basis}: complete, source/scratch 600x3, {result['elapsed_seconds']:.1f}s",
          flush=True)
    return dict(seed=seed, basis=basis, result=result_path.name,
                result_sha256=sha(result_path), target_split_sha256=result["target_split_sha256"],
                resumed=False)


def prepare_manifest(path: Path) -> dict:
    config_path = path / "config.json"
    data_manifest_path = path / "data_manifest.json"
    prepared = json.loads(config_path.read_text())
    public = json.loads(data_manifest_path.read_text())
    seeds = [int(seed) for seed in prepared["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Prepared seed list must be nonempty and unique")
    source_sha = _source_hashes()
    expected_engine = prepared["source_sha256"]["image_reuse_engine.py"]
    if source_sha["image_reuse_engine.py"] != expected_engine:
        raise RuntimeError("Current reuse engine differs from the prepared pinned engine")
    archive = public_archive(path)
    common_hashes = {name: sha(path / name) for name in
                     ("config.json", "data_manifest.json", archive.name)}
    # All required perception artifacts must already exist.  The runner never
    # waits on, retrains, or modifies an unfinished perception stage.
    seed_hashes = {}
    for seed in seeds:
        filenames = (f"perception_seed{seed}.pt", f"perception_seed{seed}.json", f"codes_seed{seed}.npz")
        hashes = {name: sha(path / name) for name in filenames}
        perception = json.loads((path / f"perception_seed{seed}.json").read_text())
        if (perception["checkpoint_sha256"] != hashes[f"perception_seed{seed}.pt"]
                or perception["codes_sha256"] != hashes[f"codes_seed{seed}.npz"]):
            raise RuntimeError(f"Perception seed{seed} artifact hashes disagree")
        seed_hashes[seed] = hashes
    snapshot_name = (f"frozen_reuse_sources_{source_sha[Path(__file__).name][:12]}_"
                     f"{source_sha['image_reuse_engine.py'][:12]}")
    snapshot = path / snapshot_name
    snapshot.mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    for name, digest in source_sha.items():
        target = snapshot / name
        if target.exists() and sha(target) != digest:
            raise RuntimeError(f"Reuse source snapshot changed: {target.name}")
        if not target.exists():
            target.write_bytes((here / name).read_bytes())
    jobs = []
    for seed in seeds:
        for basis in BASES:
            jobs.append({
                "seed": seed, "basis": basis, "capacity": 2,
                "config": json.loads(canonical(asdict(corrected_config(basis)))),
                "source_tasks": int(public["source_tasks"]),
                "target_tasks": int(public["target_tasks"]),
                "public_archive": archive.name,
                "source_sha256": source_sha,
                "source_snapshot": snapshot_name,
                "input_sha256": {**common_hashes, **seed_hashes[seed]},
            })
    contract = dict(
        protocol="frozen_image_reuse_matched_600x3_v1",
        source_sha256=source_sha, source_snapshot=snapshot_name,
        input_sha256={**common_hashes, **{name: digest for hashes in seed_hashes.values()
                                         for name, digest in hashes.items()}},
        seeds=seeds, bases=list(BASES), jobs=jobs,
        no_grading_artifacts_opened=True,
        paired_target_splits="same learner seed and opaque task order for both bases; checked after completion",
        budget_comparison="source and scratch each use 600 optimizer updates per restart and 3 restarts; scratch sees only target support",
        versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
    )
    manifest_path = path / MANIFEST_NAME
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["contract"] != contract:
            raise RuntimeError("Existing frozen reuse manifest has a different contract")
        return existing
    manifest = dict(contract=contract, created_utc=datetime.now(timezone.utc).isoformat(),
                    status="ready", completed_jobs=[], paired_target_splits_verified=False)
    atomic_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    path = args.output.resolve()
    torch.set_num_threads(1)
    manifest = prepare_manifest(path)
    manifest["status"] = "running"
    atomic_json(path / MANIFEST_NAME, manifest)
    completed = {}
    try:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(reuse_one, str(path), contract)
                       for contract in manifest["contract"]["jobs"]]
            for future in as_completed(futures):
                record = future.result()
                completed[(record["seed"], record["basis"])] = record
                manifest["completed_jobs"] = [completed[key] for key in sorted(completed)]
                atomic_json(path / MANIFEST_NAME, manifest)
        for seed in manifest["contract"]["seeds"]:
            if completed[(seed, "dsreg")]["target_split_sha256"] != \
                    completed[(seed, "unrotated")]["target_split_sha256"]:
                raise RuntimeError(f"Seed{seed}: DSReg and unrotated target splits differ")
        _check_hashes(path, manifest["contract"]["input_sha256"])
        _check_sources(manifest["contract"]["source_sha256"])
        manifest.update(status="complete", paired_target_splits_verified=True,
                        completed_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(path / MANIFEST_NAME, manifest)
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        atomic_json(path / MANIFEST_NAME, manifest)
        raise


if __name__ == "__main__":
    main()
