import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from common.datasets import shapes3d
from experiments.shapes3d_sweeps.run import Config as SweepConfig, training_batches
from hypercube.coupled import images
from .objectives import CIFAR_BLOCK_SIZES, METHODS, Objective
from .run import NEAR_COLLAPSE_STD, configuration, epoch_batches, run


class CifarFixture:
    """Small deterministic RGB dataset exercising the real transforms and probe code."""
    def __init__(self, root, train, transform):
        self.transform = transform
        rng = np.random.default_rng(45 if train else 54)
        self.images = rng.integers(256, size=(23 if train else 10, 32, 32, 3), dtype=np.uint8)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), int(i % 10)


class RunnerTests(unittest.TestCase):
    def test_twelve_production_configs_and_batch_counts(self):
        for name in METHODS:
            for dataset, dim, expected_steps in (("cifar10", 32, 3910), ("shapes3d", 6, 37500)):
                with patch("common.datasets.shapes3d.dataset_manifest", return_value={}):
                    cfg = configuration(dataset, name, Path("."), 4)
                self.assertEqual((cfg["dim"], cfg["epochs"], cfg["batch_size"]), (dim, 10, 128))
                self.assertEqual(cfg["epochs"] * math.ceil(cfg["images_per_epoch"] / 128), expected_steps)
        self.assertEqual(50_000 % 128, 80)

    def test_identical_cifar_input_across_methods_including_partial_batch(self):
        with patch.object(images, "CIFAR10", CifarFixture):
            data = images.cifar_training_data(Path("."))
        expected = None
        for name in (*METHODS, *CIFAR_BLOCK_SIZES):
            cfg = configuration("cifar10", name, Path("."), 0)
            cfg.update(batch_size=10, images_per_epoch=23)
            torch.manual_seed(0)
            Objective(name, 32, cfg["regularizer"])  # The predictor consumes global RNG on construction.
            batches = list(epoch_batches(data, cfg, 0))
            self.assertEqual([batch.size(1) for batch in batches], [10, 10, 3])
            actual = torch.cat(batches, dim=1)
            self.assertFalse(torch.equal(actual[0], actual[1]))
            if expected is None:
                expected = actual
            self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(torch.equal(expected, torch.cat(list(epoch_batches(data, cfg, 1)), dim=1)))

    def test_both_runners_deliver_the_same_full_grid_ou_images_each_epoch(self):
        from scipy.special import ndtr

        sizes = (1, 2, 2, 2, 2, 1)
        with TemporaryDirectory() as tmp, patch.object(shapes3d, "SIZES", sizes), patch.object(shapes3d, "PAIRS_PER_EPOCH", 96):
            path = Path(tmp)
            pixels = np.random.default_rng(3).integers(0, 256, (16, 64, 64, 3), dtype=np.uint8)
            np.save(path / "images.npy", pixels)
            with patch.object(shapes3d, "dataset_manifest", return_value={}):
                cfg = configuration("shapes3d", "sigreg_full", path, 0)
            cfg["batch_size"] = 16
            self.assertEqual(cfg["training_pair"], {"transition": "ornstein_uhlenbeck", "rho": 0.95})
            earlier = iter(training_batches(SweepConfig("sigreg", 6, 1, 0, 12, 16), path, 0))
            used = set()
            for epoch in range(2):
                rng = np.random.default_rng(1000 + 10000 * epoch)
                first = rng.standard_normal((96, 6))
                second = 0.95 * first + np.sqrt(1 - 0.95**2) * rng.standard_normal(first.shape)
                ids = np.stack([shapes3d.index((ndtr(z) * sizes).astype(int)) for z in (first, second)])
                used.update(ids.flatten())
                expected = torch.from_numpy(pixels[ids]).permute(0, 1, 4, 2, 3).float() / 255
                batches = list(epoch_batches(path, cfg, epoch))
                self.assertTrue(torch.equal(torch.cat(batches, dim=1), expected))
                for batch in batches:
                    self.assertTrue(torch.equal(next(earlier), batch))
            self.assertEqual(used, set(range(16)))
            self.assertIsNone(next(earlier, None))

    def test_shapes_cache_rejects_invalid_dimensions_and_dtype_despite_valid_manifest(self):
        with TemporaryDirectory() as tmp, patch.object(shapes3d, "SIZES", (1,) * 6):
            root = Path(tmp)
            manifest = dict(dataset="Shapes3D", sizes=shapes3d.SIZES, factors=shapes3d.FACTORS)
            (root / "manifest.json").write_text(json.dumps(manifest))
            configuration("shapes3d", "energy", root, 0)
            cases = [((1, 32, 32, 3), np.uint8), ((2, 64, 64, 3), np.uint8),
                     ((1, 64, 64, 1), np.uint8), ((1, 64, 64, 3), np.float32)]
            for shape, dtype in cases:
                with self.subTest(shape=shape, dtype=dtype):
                    np.save(root / "images.npy", np.zeros(shape, dtype=dtype))
                    with self.assertRaisesRegex(ValueError, "Invalid Shapes3D cache"):
                        shapes3d.ShapeImages(root, np.array([[0, 0]]))[0]

    def test_cifar_train_evaluate_and_reload_with_predictor(self):
        with TemporaryDirectory() as tmp, patch.object(images, "CIFAR10", CifarFixture):
            root = Path(tmp)
            cfg = configuration("cifar10", "block_local_proxy", root, 0)
            cfg.update(epochs=1, images_per_epoch=23, batch_size=16)
            run(cfg, root, "cpu", root)
            out = root / "cifar10" / "block_local_proxy" / "seed-0"
            state = torch.load(out / "epoch-1.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state["config"], cfg)
            self.assertTrue(any(k.startswith("predictor.blocks.") for k in state["objective"]))
            self.assertEqual(state["final"]["step"], 2)
            with patch("experiments.regularizers.run.train", side_effect=AssertionError("unexpected retraining")):
                run(cfg, root, "cpu", root)
            row = json.loads((out / "metrics.json").read_text())
            for key in ("linear_top1", "projection_top1", "knn20", "projection_knn20"):
                self.assertTrue(0 <= row[key] <= 100)
            model = images.ImageEncoder(32).eval()
            model.load_state_dict(state["encoder"])
            test_data = CifarFixture(root, False, images.T.Compose([images.T.ToTensor(), images.NORMALIZE]))
            with torch.no_grad():
                z = model(torch.stack([test_data[i][0] for i in range(len(test_data))]))
            torch.testing.assert_close(torch.tensor(row["coordinate_std"]), z.std(0, unbiased=False))
            self.assertAlmostEqual(row["mean_coordinate_std"], float(np.mean(row["coordinate_std"])))
            self.assertEqual(row["coordinate_std_source"], "cifar10_test")
            with (root / "summary.csv").open() as f:
                self.assertEqual([r["method"] for r in csv.DictReader(f)], ["block_local_proxy"])
            with self.assertRaisesRegex(ValueError, "Different run configuration"):
                run(dict(cfg, weight=0.5), root, "cpu", root)
            # Change the saved projector while leaving the last training batch's statistics intact.
            weight = state["encoder"]["head.2.weight"]
            state["encoder"]["head.2.bias"].zero_()
            for scale, expected in ((1e-7, "near_collapse"), (0, "collapsed")):
                weight.mul_(scale)
                torch.save(state, out / "epoch-1.pt")
                run(cfg, root, "cpu", root)
                row = json.loads((out / "metrics.json").read_text())
                self.assertEqual(row["status"], expected)
                self.assertLessEqual(max(row["coordinate_std"]), NEAR_COLLAPSE_STD)

    def test_failed_run_preserves_last_completed_epoch_and_retry_starts_fresh(self):
        with TemporaryDirectory() as tmp, patch.object(images, "CIFAR10", CifarFixture):
            root = Path(tmp)
            cfg = configuration("cifar10", "energy", root, 0)
            cfg.update(images_per_epoch=23, batch_size=16)
            original = Objective.forward
            def fail_after_two_batches(obj, z, *rngs):
                nonlocal calls
                calls += 1
                if calls > 2:
                    raise FloatingPointError("Injected nonfinite objective")
                return original(obj, z, *rngs)
            calls = 0
            out = root / "cifar10" / "energy" / "seed-0"
            with patch.object(Objective, "forward", fail_after_two_batches):
                with self.assertRaisesRegex(FloatingPointError, "epoch 2, step 3"):
                    run(cfg, root, "cpu", root)
                first, = json.loads((out / "training.json").read_text())
                row = json.loads((out / "metrics.json").read_text())
                self.assertEqual((row["epochs"], row["failed_epoch"], row["failed_step"]), (1, 2, 3))
                self.assertEqual(row["coordinate_std_source"], "last_completed_training_batch")
                with (root / "summary.csv").open() as f:
                    summary, = csv.DictReader(f)
                for key in ("base_loss", "regularizer_loss", "mean_coordinate_std"):
                    self.assertEqual(row[key], first[key])
                    self.assertEqual(float(summary[key]), first[key])
                with self.assertRaisesRegex(FloatingPointError, "epoch 1, step 1"):
                    run(cfg, root, "cpu", root)
            row = json.loads((out / "metrics.json").read_text())
            self.assertEqual((row["status"], row["epochs"], row["failed_epoch"], row["failed_step"]),
                             ("nonfinite", 0, 1, 1))
            self.assertNotIn("base_loss", row)
            self.assertEqual(json.loads((out / "training.json").read_text()), [])
            self.assertFalse((out / "epoch-10.pt").exists())

    def test_finite_interaction_gradient_overflows_adam_second_moment(self):
        with TemporaryDirectory() as tmp, patch.object(images, "CIFAR10", CifarFixture):
            root = Path(tmp)
            cfg = configuration("cifar10", "interaction", root, 0)
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(3000)
            x = torch.randn(2, 23, 32, generator=torch.Generator().manual_seed(17))
            with patch("experiments.regularizers.run.ImageEncoder", return_value=model), patch(
                "experiments.regularizers.run.image_forward", side_effect=lambda model, views: x * model.weight
            ):
                with self.assertRaisesRegex(FloatingPointError, "Nonfinite Adam moment at epoch 1, step 1"):
                    run(cfg, root, "cpu", root)
            self.assertTrue(model.weight.isfinite().all() and model.weight.grad.isfinite().all())
            self.assertFalse((root / "cifar10/interaction/seed-0/epoch-10.pt").exists())
