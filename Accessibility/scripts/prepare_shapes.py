#!/usr/bin/env python3
"""Download and validate official Shapes3D; cache a fixed 50k-image subset."""
import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request
import h5py
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import save, sha
from src.shapes_tracks import factor_indices, heldout_mask

URL = 'https://storage.googleapis.com/3d-shapes/3dshapes.h5'
MD5 = '099a2078d58cec4daad0702c55d06868'


def prepare(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original = directory/'3dshapes.h5'
    if not original.exists():
        temporary = directory/'3dshapes.h5.partial'
        urllib.request.urlretrieve(URL, temporary)
        temporary.rename(original)
    if hashlib.md5(original.read_bytes()).hexdigest() != MD5:
        raise ValueError('Shapes3D download does not match the official object MD5')
    with h5py.File(original, 'r') as source:
        assert source['images'].shape == (480000, 64, 64, 3)
        assert source['labels'].shape == (480000, 6)
        labels = source['labels'][:]
        indices = factor_indices(labels)
        assert tuple(len(np.unique(indices[:, i])) for i in range(6)) == (10, 10, 10, 8, 4, 15)
        heldout = heldout_mask(indices)
        generator = np.random.default_rng(20261123)
        ids = np.sort(np.concatenate([generator.choice(np.flatnonzero(~heldout), 42000, replace=False),
                                     generator.choice(np.flatnonzero(heldout), 8000, replace=False)]))
        images = np.lib.format.open_memmap(directory/'shapes_images.npy', mode='w+', dtype='uint8', shape=(50000, 3, 32, 32))
        for start in range(0, len(labels), 2048):
            selected = np.flatnonzero((ids >= start) & (ids < start+2048))
            block = source['images'][start:start+2048][ids[selected]-start]
            small = block.astype(np.float32).reshape(-1, 32, 2, 32, 2, 3).mean((2, 4)).round().astype('uint8')
            images[selected] = small.transpose(0, 3, 1, 2)
        images.flush()
        np.savez_compressed(directory/'shapes_labels.npz', labels=labels[ids], indices=indices[ids], image_ids=ids)
    manifest = dict(url=URL, source='https://github.com/google-deepmind/3d-shapes', md5=MD5,
        sha256=sha(original), original_shape=[480000, 64, 64, 3], subset_shape=[50000, 3, 32, 32],
        subset_seed=20261123, seen_count=42000, heldout_count=8000,
        heldout_rule='(object_hue_index + shape_index) % 5 == 0',
        images_sha256=sha(directory/'shapes_images.npy'), labels_sha256=sha(directory/'shapes_labels.npz'))
    save(directory/'shapes_manifest.json', manifest)
    print('Prepared validated 50,000-image Shapes3D subset', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default='/home/wg-fhu/GoodRepresentations/Accessibility/results/datasets')
    prepare(parser.parse_args().directory)
