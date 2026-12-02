"""Shapes3D indexing, fixed protocols, and streaming conversion of the official HDF5."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from torch.utils.data import DataLoader

DEFAULT_ROOT = Path(__file__).resolve().parent / "data"

FACTORS = ("floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation")
SIZES = (10, 10, 10, 8, 4, 15)
HOLDOUT = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 0), (5, 1), (6, 2), (7, 3))
PAIRS = tuple(itertools.product(range(10), range(4)))
OU_RHO = 0.95
TRAINING_PAIR = {"transition": "ornstein_uhlenbeck", "rho": OU_RHO}
PAIRS_PER_EPOCH = 480_000
EPOCH_SEED_STRIDE = 10_000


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


def _grid(latents):
    return np.minimum((ndtr(latents) * SIZES).astype(int), np.array(SIZES) - 1)


def gaussian_ids(count, protocol, rng):
    accepted = []
    remaining = count
    while remaining:
        samples = _grid(rng.standard_normal((remaining, len(SIZES))))
        ids = index(samples[seen(samples, protocol)])
        accepted.append(ids)
        remaining -= len(ids)
    return np.concatenate(accepted)


def gaussian_pair_ids(count, protocol, rng, *, excluded_ids=()):
    """Sample OU pairs before quantization. Both views must belong to the training split."""
    pairs = np.empty((count, 2), dtype=np.int64)
    excluded = np.zeros(int(np.prod(SIZES)), dtype=bool)
    ids = np.asarray(excluded_ids, dtype=np.int64)
    if np.any((ids < 0) | (ids >= len(excluded))):
        raise ValueError("Excluded Shapes3D row ID outside the factor grid")
    excluded[ids] = True
    if len(ids) and not seen(factors(np.flatnonzero(~excluded)), protocol).any():
        raise ValueError("No eligible Shapes3D training images")
    filled = 0
    while filled < count:
        size = min(count - filled, 16384)
        first = rng.standard_normal((size, len(SIZES)))
        second = OU_RHO * first + np.sqrt(1 - OU_RHO**2) * rng.standard_normal(first.shape)
        left, right = _grid(first), _grid(second)
        keep = seen(left, protocol) & seen(right, protocol)
        left_ids, right_ids = index(left), index(right)
        keep &= ~(excluded[left_ids] | excluded[right_ids])
        end = filled + np.count_nonzero(keep)
        pairs[filled:end, 0] = left_ids[keep]
        pairs[filled:end, 1] = right_ids[keep]
        filled = end
    return pairs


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
        # Read along the HDF5 chunk boundaries so each compressed tile is decoded once.
        batch = images.chunks[0] if images.chunks else 512
        for start in range(0, total, batch):
            chunk = images[start : start + batch]
            mapped[start : start + len(chunk)] = chunk
            digest.update(chunk)
        mapped.flush()
        del mapped
        tmp.replace(output / "images.npy")
    manifest = dict(dataset="Shapes3D", factors=FACTORS, sizes=SIZES,
                    levels=[x.tolist() for x in levels], images_sha256=digest.hexdigest(),
                    source=source.name)
    tmp = output / "manifest.partial.json"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(output / "manifest.json")


def dataset_manifest(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest["dataset"] != "Shapes3D"
        or tuple(manifest["sizes"]) != SIZES
        or tuple(manifest["factors"]) != FACTORS
    ):
        raise ValueError("Unexpected Shapes3D manifest")
    return manifest


def open_images(root):
    path = root / "images.npy"
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (int(np.prod(SIZES)), 64, 64, 3)
    if images.shape != expected or images.dtype != np.uint8:
        raise ValueError(f"Invalid Shapes3D cache {path}: expected uint8 {expected}, got {images.dtype} {images.shape}")
    return images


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


class BrightnessViews:
    """Two independent scalar brightness transforms of the same rendered scene."""
    def __init__(self, root):
        self.root = root
        self.images = None

    def __len__(self):
        return int(np.prod(SIZES))

    def __getitem__(self, index):
        if self.images is None:
            self.images = open_images(self.root)
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1).float().div_(255)
        return tuple(image * (0.9 + 0.1 * torch.rand(())) for _ in range(2))


class ShapeImages:
    def __init__(self, root, pairs):
        self.root = root
        self.pairs = pairs
        self.images = None

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        if self.images is None:
            self.images = open_images(self.root)
        pixels = torch.from_numpy(self.images[self.pairs[i]]).permute(0, 3, 1, 2)
        return pixels.float().div_(255).unbind(0)


def full_grid_batches(root, count, batch_size, workers, data_seed):
    """Unaugmented OU pairs sampled with replacement from every Shapes3D scene."""
    pairs = gaussian_pair_ids(count, "A", np.random.default_rng(data_seed))
    loader = DataLoader(ShapeImages(root, pairs), batch_size=batch_size, num_workers=workers,
                        generator=torch.Generator().manual_seed(data_seed))
    for pair in loader:
        yield torch.stack(pair)
