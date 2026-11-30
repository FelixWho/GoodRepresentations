"""Shapes3D indexing, fixed protocols, and streaming conversion of the official HDF5."""

import argparse
import itertools
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from hypercube.coupled.core import write_json

FACTORS = ("floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation")
SIZES = (10, 10, 10, 8, 4, 15)
HOLDOUT = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 0), (5, 1), (6, 2), (7, 3))
PAIRS = tuple(itertools.product(range(10), range(4)))


def index(factors):
    return np.ravel_multi_index(np.asarray(factors).T, SIZES)


def factors(ids):
    return np.stack(np.unravel_index(ids, SIZES), axis=-1)


def seen(states, protocol):
    if protocol == "A":
        return np.ones(len(states), dtype=bool)
    if protocol != "B":
        raise ValueError(protocol)
    return ~np.isin(4 * states[:, 2] + states[:, 4], [4 * h + s for h, s in HOLDOUT])


def gaussian_ids(count, protocol, rng):
    accepted = []
    remaining = count
    while remaining:
        samples = np.minimum(
            (ndtr(rng.standard_normal((remaining, 6))) * SIZES).astype(int), np.array(SIZES) - 1
        )
        ids = index(samples[seen(samples, protocol)])
        accepted.append(ids)
        remaining -= len(ids)
    return np.concatenate(accepted)


def prepare(source, output):
    import h5py

    output.mkdir(parents=True, exist_ok=True)
    total = int(np.prod(SIZES))
    with h5py.File(source, "r") as h5:
        labels = h5["labels"][:]
        images = h5["images"]
        if labels.shape != (total, 6) or images.shape != (total, 64, 64, 3) or images.dtype != np.uint8:
            raise ValueError("Expected the original 480,000-image Shapes3D HDF5")
        levels = [np.unique(labels[:, i]) for i in range(6)]
        if tuple(map(len, levels)) != SIZES:
            raise ValueError("Incorrect Shapes3D factor levels")
        codes = np.column_stack([np.searchsorted(v, labels[:, i]) for i, v in enumerate(levels)])
        if not np.array_equal(index(codes), np.arange(total)):
            raise ValueError("HDF5 rows do not follow the documented factor order")
        tmp = output / "images.partial.npy"
        mapped = np.lib.format.open_memmap(tmp, mode="w+", dtype=images.dtype, shape=images.shape)
        digest = hashlib.sha256()
        for start in range(0, total, 512):
            chunk = images[start : start + 512]
            mapped[start : start + 512] = chunk
            digest.update(chunk)
        mapped.flush()
        del mapped
        tmp.replace(output / "images.npy")
    write_json(
        output / "manifest.json",
        dict(
            dataset="Shapes3D",
            factors=FACTORS,
            sizes=SIZES,
            levels=[x.tolist() for x in levels],
            images_sha256=digest.hexdigest(),
            source=source.name,
        ),
    )


def dataset_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest["dataset"] != "Shapes3D"
        or tuple(manifest["sizes"]) != SIZES
        or tuple(manifest["factors"]) != FACTORS
    ):
        raise ValueError("Unexpected Shapes3D manifest")
    return manifest


def sweep_panels(rng, protocol, forbidden, count=12):
    panels = []
    for axis, size in enumerate(SIZES):
        sweeps = []
        while len(sweeps) < count:
            base = rng.integers(SIZES)
            states = np.tile(base, (size, 1))
            states[:, axis] = np.arange(size)
            ids = index(states[seen(states, protocol)])
            if len(ids) >= 2 and forbidden.isdisjoint(ids):
                sweeps.append(ids.tolist())
                forbidden.update(ids)
        panels.append(sweeps)
    return panels


def evaluation_plan(protocol):
    rng = np.random.default_rng(706)
    reserved = set()
    calibration = sweep_panels(rng, protocol, reserved)
    # Every gallery includes all 40 hue/shape targets at one nuisance configuration.
    galleries = []
    while len(galleries) < 12:
        states = np.tile(rng.integers(SIZES), (40, 1))
        states[:, [2, 4]] = PAIRS
        ids = index(states)
        if reserved.isdisjoint(ids):
            galleries.append(ids.tolist())
            reserved.update(ids)
    test = sweep_panels(rng, protocol, reserved)
    all_ids = np.arange(np.prod(SIZES))
    eligible = all_ids[seen(factors(all_ids), protocol) & ~np.isin(all_ids, list(reserved))]
    fit, query = rng.choice(eligible, size=(2, 2048), replace=False)
    return dict(
        protocol=protocol,
        holdout=HOLDOUT if protocol == "B" else (),
        calibration_sweeps=calibration,
        test_sweeps=test,
        galleries=galleries,
        probe_fit=fit.tolist(),
        probe_test=query.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hdf5", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    prepare(a.hdf5, a.output)
