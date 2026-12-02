import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from common.datasets.shapes3d.sweeps import independent_assignment, response_matrix
from hypercube.coupled import composition, geometry, shapes
from hypercube.coupled.core import BASE, diffusion, factorize, kernel, losses, parameters, train_step
from hypercube.exp3_continuous.objective import regularizer


class DiffusionTests(unittest.TestCase):
    def test_rejects_false_cholesky_success(self):
        k = torch.eye(4, dtype=torch.float64)
        bad = k.clone()
        bad[-1, -1] = torch.nan
        with patch("torch.linalg.cholesky_ex", return_value=(bad, torch.tensor(0))):
            root = factorize(k)
            torch.testing.assert_close(root @ root.T, k)

    def test_corrupt_kernel_and_indefinite_kernel(self):
        k = torch.eye(2, dtype=torch.float64)
        k[0, 0] = torch.nan
        with patch("torch.linalg.cholesky_ex") as chol, self.assertRaisesRegex(ValueError, "Nonfinite"):
            factorize(k)
        chol.assert_not_called()
        k[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            factorize(k)

    def test_adaptive_jitter_is_logged_and_bounded(self):
        k = torch.diag(torch.tensor([1., -5e-16], dtype=torch.float64))
        with patch("scipy.linalg.eigh", side_effect=np.linalg.LinAlgError("did not converge")):
            with self.assertLogs("hypercube.coupled.core", level="WARNING") as log:
                root = factorize(k)
            jitter = float(log.records[0].args[0])
            self.assertEqual(jitter, 10 * torch.finfo(k.dtype).eps)
            torch.testing.assert_close(root @ root.T, k + jitter * torch.eye(2, dtype=k.dtype), atol=1e-28, rtol=1e-15)
            k[1, 1] = -1e-4
            with self.assertRaisesRegex(ValueError, "jitter limit"):
                factorize(k)

    def test_nonfinite_gradient_stops_before_adam_update(self):
        model = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.Adam(model.parameters())
        for bad in (torch.nan, torch.inf):
            original = model.weight.detach().clone()
            with model.weight.register_hook(lambda grad: torch.full_like(grad, bad)):
                with self.assertRaisesRegex(ValueError, "Nonfinite gradient at step 12"):
                    train_step(model.weight.sum(), model, opt, 12)
            torch.testing.assert_close(model.weight, original)
            self.assertFalse(opt.state)

    def test_singular_kernel_and_exact_paired_gradients(self):
        z = torch.randn(2, 6, 3, dtype=torch.float64)
        z[:, 1] = z[:, 0]
        z.requires_grad_()
        k = kernel(z, 1.3)
        root = factorize(k)
        torch.testing.assert_close(root @ root.T, k)
        generator = torch.Generator().manual_seed(9)
        white = torch.randn(6, 3, generator=generator, dtype=z.dtype)
        (g,) = torch.autograd.grad(diffusion(z, 1.3, 0.4, generator.manual_seed(9)), z)
        torch.testing.assert_close(g[0], -0.4 * (root @ white) / 12)
        torch.testing.assert_close(g[0], g[1])
        self.assertFalse(k.requires_grad)

    def test_original_regularizers(self):
        z = torch.randn(2, 11, 4)
        for method in BASE:
            rng = torch.Generator().manual_seed(7)
            settings = {"h": 1.0, "sigma": 0.2} if method in ("M3", "M4") else None
            a, r, diff = losses(z, method, rng, torch.Generator(), settings)
            torch.testing.assert_close(a, (z[0] - z[1]).square().sum(-1).mean())
            torch.testing.assert_close(r, regularizer(z, BASE[method], rng.manual_seed(7)))
            if settings is None:
                self.assertEqual(diff.item(), 0.0)

    def test_pilot_domain_is_checked(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.json"
            path.write_text(
                json.dumps(
                    dict(
                        domain="binary",
                        protocol="paired-rbf-v1",
                        checks_passed=True,
                        settings={"moments": {"h": 1.0, "sigma": 0.1}},
                    )
                )
            )
            with self.assertRaises(ValueError):
                parameters("M3", path, "cifar10")

            record = json.loads(path.read_text())
            record["domain"] = "shapes-A"
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "OU training pairs"):
                parameters("M3", path, "shapes-A")
            record["training_pair"] = shapes.TRAINING_PAIR
            path.write_text(json.dumps(record))
            self.assertEqual(parameters("M3", path, "shapes-A"), record["settings"]["moments"])


class ShapesTests(unittest.TestCase):
    def test_ou_training_pairs(self):
        from scipy.special import ndtr

        count = 4096
        rng = np.random.default_rng(23)
        first = rng.standard_normal((count, 6))
        second = 0.95 * first + np.sqrt(1 - 0.95**2) * rng.standard_normal(first.shape)
        expected = np.stack([shapes.index((ndtr(z) * shapes.SIZES).astype(int))
                             for z in (first, second)], axis=1)
        actual = shapes.gaussian_pair_ids(count, "A", np.random.default_rng(23))
        np.testing.assert_array_equal(actual, expected)

        restricted = shapes.gaussian_pair_ids(count, "B", np.random.default_rng(23))
        valid = shapes.seen(shapes.factors(expected.ravel()), "B").reshape(count, 2).all(axis=1)
        np.testing.assert_array_equal(restricted[:valid.sum()], expected[valid])
        self.assertEqual(restricted.shape, (count, 2))
        self.assertTrue(shapes.seen(shapes.factors(restricted.ravel()), "B").all())

    def test_loader_returns_both_selected_images(self):
        from hypercube.coupled.images import batch_stream

        # Encode each row ID in three pixel channels to check the complete loader path.
        sizes = (1, 1, 10, 1, 4, 2)
        rows = np.arange(np.prod(sizes))
        pixels = (rows[:, None] >> np.array([0, 8, 16])).astype(np.uint8)
        with TemporaryDirectory() as tmp, patch("common.datasets.shapes3d.SIZES", sizes):
            np.save(Path(tmp) / "images.npy", np.broadcast_to(pixels[:, None, None, :], (len(rows), 64, 64, 3)))
            batches = list(batch_stream("shapes-B", Path(tmp), 1, 2, 4, 0, count=7))
            pairs = shapes.gaussian_pair_ids(7, "B", np.random.default_rng(1001))
        actual = torch.cat(batches, dim=1)[:, :, :, 0, 0]
        expected = torch.from_numpy(pixels[pairs.T]).float() / 255
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_heldout_protocol_and_panels(self):
        plan = shapes.evaluation_plan("B")
        cal = {i for axis in plan["calibration_sweeps"] for sweep in axis for i in sweep}
        test = {i for axis in plan["test_sweeps"] for sweep in axis for i in sweep}
        galleries = set().union(*plan["galleries"])
        self.assertTrue((cal | set(plan["probe_fit"])).isdisjoint(test | galleries | set(plan["probe_test"])))
        training = shapes.gaussian_ids(5000, "B", np.random.default_rng(9))
        self.assertTrue(shapes.seen(shapes.factors([*cal, *plan["probe_fit"], *training]), "B").all())
        for ids in plan["galleries"]:
            self.assertEqual(list(map(tuple, shapes.factors(ids)[:, [2, 4]])), list(shapes.PAIRS))
        cases = list(composition.examples("B"))
        self.assertEqual({shapes.PAIRS[t] for t, *_ in cases}, set(shapes.PAIRS))
        self.assertTrue(all(shapes.PAIRS[i] not in shapes.HOLDOUT for _, *sources in cases for i in sources))

    def test_path_distinguishes_bending_speed_and_collapse(self):
        levels = np.arange(3)
        bent = geometry.path_metrics(np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]]), levels, 0)
        self.assertAlmostEqual(bent["straightness"], 0.5)
        nonlinear = geometry.path_metrics(np.array([[0.0, 0.0], [0.2, 0.0], [1.0, 0.0]]), levels, 0)
        self.assertEqual(nonlinear["straightness"], 0.0)
        self.assertAlmostEqual(nonlinear["parameterization"], 0.3)
        self.assertIsNone(geometry.path_metrics(np.ones((3, 2)), levels, 0)["straightness"])

    def test_closed_path_retains_its_squared_movement_share(self):
        levels = np.arange(3)
        path = np.array([[0., 0.], [2., 1.], [0., 0.]])
        row = geometry.path_metrics(path, levels, 0, squared_steps=True)
        self.assertAlmostEqual(row["assigned_share"], 4 / 5)
        self.assertIsNone(row["straightness"])
        self.assertIsNone(row["parameterization"])
        self.assertIsNone(geometry.path_metrics(path, levels, -1, squared_steps=True)["assigned_share"])
        flat = np.zeros_like(path)
        self.assertIsNone(geometry.path_metrics(flat, levels, 0, squared_steps=True)["assigned_share"])

    def test_response_json_distinguishes_zero_share_from_undefined_share(self):
        def encode(ids):
            z = shapes.factors(ids).astype(float)
            z[:, 3] = 0  # The encoder ignores scale.
            return z

        plan = shapes.evaluation_plan("A", shared_sweeps=True)
        plan["test_sweeps"] = [axis[:1] for axis in plan["test_sweeps"]]
        order = independent_assignment(response_matrix(encode, plan["calibration_sweeps"], 1))
        test = response_matrix(encode, plan["test_sweeps"], 1)
        levels = [np.arange(n) for n in shapes.SIZES]
        pixels = np.broadcast_to(np.uint8(0), (np.prod(shapes.SIZES), 2, 2, 3))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            scores = geometry.evaluate(encode, pixels, plan, levels, order, out, squared_response=test.T)
            report = json.loads((out / "responses.json").read_text())
        self.assertEqual(report["shares"][3], [None] * 6)
        self.assertEqual(report["shares"][0], [1., 0., 0., 0., 0., 0.])
        self.assertTrue(report["negligible"][3])
        self.assertIsNone(scores["selectivity"])

    def test_matching_and_additive_composition(self):
        plan = shapes.evaluation_plan("B")

        def encode(ids):
            return shapes.factors(ids).astype(float)

        _, order = geometry.assignment(encode, plan["calibration_sweeps"])
        np.testing.assert_array_equal(order, np.arange(6))

        class Pixels:
            def __getitem__(self, idx):
                return np.zeros((4, 4, 3), dtype=np.uint8)

        with TemporaryDirectory() as tmp:
            plan["galleries"] = plan["galleries"][:1]
            metrics = composition.evaluate(encode, Pixels(), plan, order, Path(tmp))
            for group in ("seen", "unseen"):
                for operator, accuracy in (
                    ("swap", 1.0),
                    ("arithmetic", 1.0),
                    ("wrong_edit", 0.0),
                    ("no_edit", 0.0),
                ):
                    self.assertEqual(metrics[f"{group}_{operator}_accuracy"], accuracy)

            # Floor hue and object hue can share the target coordinate.
            order[0] = order[2]
            shared = composition.evaluate(encode, Pixels(), plan, order, Path(tmp))
            for group in ("seen", "unseen"):
                self.assertEqual(shared[f"{group}_swap_accuracy"], 1.0)
                self.assertNotIn(f"{group}_wrong_edit_accuracy", shared)

    def test_collapsed_factor_has_no_assignment(self):
        plan = shapes.evaluation_plan("A")

        def encode(ids):
            z = shapes.factors(ids).astype(float)
            z[:, 2] = 0
            return z

        _, order = geometry.assignment(encode, plan["calibration_sweeps"])
        self.assertEqual(order[2], -1)


if __name__ == "__main__":
    unittest.main()
