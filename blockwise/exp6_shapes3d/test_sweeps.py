import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from blockwise.exp6_shapes3d.evaluate import make_panels, response_matrix
from common.datasets import shapes3d


class SweepTests(unittest.TestCase):
    def test_prepare_writes_full_and_partial_hdf5_chunks(self):
        import h5py

        pixels = np.arange(5 * 64 * 64 * 3).reshape(5, 64, 64, 3).astype(np.uint8)
        pixels[:, 0, 0, 0] = np.arange(5)
        with TemporaryDirectory() as tmp, patch.object(shapes3d, "SIZES", (1, 1, 1, 1, 1, 5)):
            source = Path(tmp) / "sample.h5"
            with h5py.File(source, "w") as h5:
                h5.create_dataset("images", data=pixels, chunks=(2, 64, 64, 3))
                h5["labels"] = shapes3d.factors(np.arange(5))
            shapes3d.prepare(source, Path(tmp))
            np.testing.assert_array_equal(np.load(Path(tmp) / "images.npy"), pixels)

    def test_block_distances_and_equal_background_weights(self):
        # The first two coordinates trade places. Their mean and norm stay fixed.
        z = np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                      [1, 0, 0, 0], [1, 0, 2, 0], [1, 0, 4, 0]])
        sweeps = [[[0, 1], [2, 3, 4]]]
        # Pair distances for the second block in the second sweep are 4, 16, 4.
        np.testing.assert_allclose(response_matrix(lambda ids: z[ids], sweeps, 2), [[1], [4]])
        np.testing.assert_allclose(response_matrix(lambda ids: z[ids], sweeps, 1),
                                   [[0.5], [0.5], [4], [0]])

    def test_factor_specific_oracle_and_reserved_images(self):
        panels, reserved = make_panels()
        for split in panels.values():
            matrix = response_matrix(shapes3d.factors, split, 1)
            self.assertTrue(np.all(matrix.diagonal() > 0))
            np.testing.assert_array_equal(matrix, np.diag(matrix.diagonal()))
        used = [i for split in panels.values() for axis in split for sweep in axis for i in sweep]
        np.testing.assert_array_equal(np.sort(used), reserved)
        pairs = shapes3d.gaussian_pair_ids(8192, "A", np.random.default_rng(1000),
                                           excluded_ids=reserved)
        self.assertEqual(pairs.shape, (8192, 2))
        self.assertFalse(np.isin(pairs, reserved).any())
