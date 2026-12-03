import csv
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from .evaluate import write_ring_probes, write_sweep_tables
from . import ring
from common.datasets.shapes3d.sweeps import make_panels, response_matrix
from hypercube.coupled.shapes import evaluation_plan
from .run import Config, main, train
from blockwise.shared.objective import objective
from common.datasets import shapes3d
from common.sigreg import sigreg
from experiments.regularizers.objectives import Objective, settings
from hypercube.coupled.core import load_model, save_model
from hypercube.exp3_continuous import objective as hypercube_objective


class SweepTests(unittest.TestCase):
    def test_ring_update_matches_three_individual_pair_losses_and_gradients(self):
        z = torch.randn(2, 12, 6, generator=torch.Generator().manual_seed(10), requires_grad=True)
        rng = torch.Generator().manual_seed(3000)
        reference_rng = torch.Generator().manual_seed(3000)
        seen = set()
        for _ in range(6):
            actual = ring.loss(z, 0.05, rng)
            starts = torch.randperm(6, generator=reference_rng)[:3].tolist()
            seen.update(starts)
            penalties = [sigreg(z[..., [i, (i + 1) % 6]], 256, generator=reference_rng) for i in starts]
            expected = (z - z.mean(0)).square().mean() + 0.05 * torch.stack(penalties).mean()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0])
        self.assertEqual(seen, set(range(6)))

    def test_ring_cli_and_wraparound_sweep(self):
        with TemporaryDirectory() as tmp, patch("experiments.shapes3d_sweeps.run.run") as launch:
            with patch("sys.argv", ["sweeps", "--method", "ring"]):
                main(default_output=Path(tmp))
            cfg, _, out = launch.call_args.args
            self.assertEqual((cfg.dim, cfg.block, cfg.projections, cfg.steps), (6, 2, 768, 37500))
            self.assertEqual(cfg.saved_settings()["pairs_1based"][-1], [6, 1])
            self.assertEqual(out, Path(tmp) / "ring-d6-b2" / "seed-0")
        z = np.array([[0] * 6, [1, 2, 3, 4, 5, 6]])
        matrix = response_matrix(lambda ids: z[ids], [[[0, 1]]], 2, groups=ring.PAIRS)
        np.testing.assert_array_equal(matrix[:, 0], [5, 13, 25, 41, 61, 37])

    def test_ring_probes_read_the_specified_coordinates(self):
        plan = evaluation_plan("A", shared_sweeps=True)
        levels = [np.arange(size) for size in shapes3d.SIZES]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_ring_probes(shapes3d.factors, plan, levels, out)
            with (out / "factor_probes.csv").open() as file:
                scores = {row["representation"]: row for row in csv.DictReader(file)}
        self.assertEqual(len(scores), 7)
        self.assertAlmostEqual(float(scores["pair_6_1"]["linear_floor_hue"]), 1)
        self.assertAlmostEqual(float(scores["pair_6_1"]["linear_orientation"]), 1)
        self.assertLess(float(scores["pair_6_1"]["linear_wall_hue"]), 0.05)
        self.assertAlmostEqual(float(scores["all_6"]["linear_scale"]), 1)

    def test_full_sigreg_baseline_has_identical_gradients_in_both_campaigns(self):
        generator = torch.Generator().manual_seed(0)
        z = torch.randn(2, 16, 6, generator=generator, requires_grad=True)
        cfg = Config("sigreg", 6, 1, 0, 1, 16)
        earlier, _ = objective(z, cfg, generator.manual_seed(3000))
        newer = Objective("sigreg_full", 6, settings("sigreg_full", 6))
        base, reg = newer(z, None, generator.manual_seed(3000), None)
        total = base + cfg.weight * reg
        self.assertTrue(torch.equal(earlier, total))
        self.assertTrue(torch.equal(torch.autograd.grad(earlier, z)[0], torch.autograd.grad(total, z)[0]))

    def test_ten_epoch_cli_defaults_preserve_widths(self):
        variants = [("sigreg", ["--dim", "6"], 6, 1), ("sigreg", [], 128, 1),
                    ("vertex", ["--dim", "24"], 24, 1), ("vertex", [], 6, 1),
                    ("continuous", [], 6, 1), ("blockwise", [], 64, 8),
                    ("blockwise", ["--block-size", "4"], 64, 4),
                    ("blockwise", ["--dim", "6", "--block-size", "3"], 6, 3),
                    ("blockwise", ["--dim", "6", "--block-size", "2"], 6, 2),
                    ("blockwise", ["--dim", "128", "--block-size", "16"], 128, 16),
                    ("vertex", ["--sigreg-alignment"], 6, 1), ("continuous", ["--sigreg-alignment"], 6, 1)]
        with TemporaryDirectory() as tmp, patch("experiments.shapes3d_sweeps.run.run") as launch:
            for method, extra, dim, width in variants:
                with self.subTest(method=method, extra=extra), patch("sys.argv", ["sweeps", "--method", method, *extra]):
                    main(default_output=Path(tmp))
                    cfg, _, out = launch.call_args.args
                    self.assertEqual((cfg.steps, cfg.batch, cfg.dim, cfg.block), (37500, 128, dim, width))
                    name = f"{method}-d{dim}-b{width}"
                    if "--sigreg-alignment" in extra:
                        name += "-sigreg-alignment"
                        self.assertEqual(cfg.saved_settings()["alignment_weight"], 1 / 24)
                    else:
                        self.assertNotIn("alignment_weight", cfg.saved_settings())
                    self.assertEqual(out, Path(tmp) / name / "seed-0")

    def test_extra_projection_rotates_with_equal_block_weight(self):
        cfg = Config("blockwise", 6, 2, 0, 3, 16)
        rng = torch.Generator().manual_seed(12)
        z = torch.randn(2, cfg.batch, cfg.dim, generator=rng, requires_grad=True)
        for step, counts in enumerate([(86, 85, 85), (85, 86, 85), (85, 85, 86), (86, 85, 85)]):
            actual, _ = objective(z, cfg, rng.manual_seed(3000), update_index=step)
            rng.manual_seed(3000)
            penalties = [sigreg(block, count, generator=rng) for block, count in zip(z.split(2, dim=-1), counts)]
            expected = (z - z.mean(0)).square().mean() + cfg.weight * torch.stack(penalties).mean()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0])

    def test_cifar_blockwise_presets_match_the_sweep_loss_and_gradient(self):
        z = torch.randn(2, 80, 32, generator=torch.Generator().manual_seed(17), requires_grad=True)
        for method, width, per_block in (("blockwise_b4", 4, 32), ("blockwise_b8", 8, 64)):
            with self.subTest(method=method):
                options = settings(method, 32)
                self.assertEqual(options, dict(block_size=width, projections_per_block=per_block))
                cfg = Config("blockwise", 32, width, 0, 1, 80)
                rng = torch.Generator().manual_seed(3000)
                expected, _ = objective(z, cfg, rng)
                base, reg = Objective(method, 32, options)(z, None, rng.manual_seed(3000), None)
                actual = base + cfg.weight * reg
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(torch.autograd.grad(actual, z)[0], torch.autograd.grad(expected, z)[0]))

    def test_lower_hypercube_alignment_uses_sigreg_alignment_gradient(self):
        views = torch.randn(2, 8, 4, generator=torch.Generator().manual_seed(17))
        for method, regularizer in (("vertex", "moments"), ("continuous", "uniform_moments")):
            with self.subTest(method=method):
                cfg = Config(method, 6, 1, 0, 1, 8, alignment_weight=1 / 24)
                model = torch.nn.Linear(4, 6, bias=False)
                z = model(views)
                centroid_mse = (z - z.mean(dim=0, keepdim=True)).square().mean()
                expected = centroid_mse + hypercube_objective.regularizer(z, regularizer, None)
                expected_grad, = torch.autograd.grad(expected, model.weight)
                with patch("experiments.shapes3d_sweeps.run.training_batches", return_value=[views]):
                    train(model, cfg, None, "cpu", 0)
                torch.testing.assert_close(model.weight.grad, expected_grad)

    def test_sigreg_trains_on_full_vectors_with_coordinatewise_evaluation(self):
        for dim in (6, 128):
            with self.subTest(dim=dim):
                cfg = Config("sigreg", dim=dim, block=1, seed=0, steps=1, batch=8)
                expected_settings = asdict(cfg)
                del expected_settings["alignment_weight"]
                self.assertEqual(cfg.saved_settings(), expected_settings)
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

    def test_factor_specific_oracle_and_shared_panels_sampled_during_training(self):
        panels, panel_ids = make_panels()
        for split in panels.values():
            matrix = response_matrix(shapes3d.factors, split, 1)
            self.assertTrue(np.all(matrix.diagonal() > 0))
            np.testing.assert_array_equal(matrix, np.diag(matrix.diagonal()))
        used = [i for split in panels.values() for axis in split for sweep in axis for i in sweep]
        np.testing.assert_array_equal(np.sort(used), panel_ids)
        plan = evaluation_plan("A", shared_sweeps=True)
        self.assertEqual(plan["calibration_sweeps"], panels["calibration"])
        self.assertEqual(plan["test_sweeps"], panels["test"])
        pairs = shapes3d.gaussian_pair_ids(8192, "A", np.random.default_rng(1000))
        self.assertTrue(np.isin(pairs, panel_ids).any(axis=0).all())

    def test_independent_winners_use_calibration_even_when_test_rankings_reverse(self):
        calibration = np.array([[8., 9., 0., 3., 0., 0.], [1., 5., 0., 3., 0., 0.]])
        test = np.array([[1., 2., 0., 0., 0., 0.], [9., 8., 0., 3., 0., 0.]])
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            obsolete_report = out / "selected_blocks_one_to_one.csv"
            obsolete_report.touch()
            order = write_sweep_tables(calibration, test, out)
            np.testing.assert_array_equal(order, [0, 0, -1, -1, -1, -1])
            self.assertFalse(obsolete_report.exists())
            with (out / "selected_blocks.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["block"] for row in rows], ["1", "1", "", "", "", ""])
            self.assertAlmostEqual(float(rows[0]["test_factor_share"]), 0.1)
            self.assertAlmostEqual(float(rows[1]["test_factor_share"]), 0.2)
