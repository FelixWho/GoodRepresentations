import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from .evaluate import make_panels, response_matrix
from .run import Config
from blockwise.shared.objective import objective
from common.datasets import shapes3d
from common.sigreg import sigreg
from hypercube.coupled.core import load_model, save_model
from hypercube.exp3_continuous import objective as hypercube_objective


class SweepTests(unittest.TestCase):
    def test_sigreg_trains_on_full_vectors_with_coordinatewise_evaluation(self):
        for dim in (6, 128):
            with self.subTest(dim=dim):
                cfg = Config("sigreg", dim=dim, block=1, seed=0, steps=1, batch=8)
                self.assertEqual(cfg.saved_settings(), asdict(cfg))
                rng = torch.Generator().manual_seed(5)
                z = torch.randn(2, cfg.batch, cfg.dim, generator=rng).requires_grad_()
                actual, _ = objective(z, cfg, rng.manual_seed(11))
                alignment = (z - z.mean(0)).square().mean()
                expected = alignment + 0.05 * sigreg(z, 256, generator=rng.manual_seed(11))
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0])

    def test_hypercube_checkpoint_requires_matching_regularizer_weights(self):
        baseline = hypercube_objective.BASELINES["moments"]
        cases = [
            ("vertex", {"vertex": 1.0, "moments": 4.0},
             patch.dict(hypercube_objective.BASELINES, moments=replace(baseline, strength=8.0))),
            ("continuous", {"uniform_w2": 1.0, "moments": 4.0},
             patch.object(hypercube_objective, "COV_WEIGHT", 8.0)),
        ]
        model = torch.nn.Linear(1, 1)
        for method, weights, change_weight in cases:
            with self.subTest(method=method), TemporaryDirectory() as tmp:
                cfg = Config(method, dim=6, block=1, seed=0, steps=1, batch=8)
                settings = cfg.saved_settings()
                self.assertEqual(settings["weights"], weights)
                self.assertNotIn("weight", settings)
                self.assertNotIn("projections", settings)
                checkpoint = Path(tmp) / "encoder.pt"
                save_model(checkpoint, model, settings)
                load_model(checkpoint, model, cfg.saved_settings())
                with change_weight, self.assertRaisesRegex(ValueError, "configuration differs"):
                    load_model(checkpoint, model, cfg.saved_settings())
                save_model(checkpoint, model, asdict(cfg))  # Legacy checkpoint without hypercube weights.
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    load_model(checkpoint, model, cfg.saved_settings())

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
