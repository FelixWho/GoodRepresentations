import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from hypercube.exp3_continuous.data import DATASET, mixing_digest
from hypercube.exp3_continuous.objective import make_encoder, regularizer, uniform_w2
from hypercube.exp3_continuous.run import read_checkpoint, score_checkpoint
from hypercube.shared.model import Setting, distribution_loss


class ObjectiveTests(unittest.TestCase):
    def test_empirical_uniform_transport(self):
        # Each half of the uniform interval maps to one of the two sorted samples.
        z = torch.tensor([[[0.75, -1.0], [-0.25, 0.0]]], dtype=torch.float64, requires_grad=True)
        loss = uniform_w2(z)
        expected = (0.25**2 + 0.25**2 + 0.5**2 + 0.5**2) / 4 + 1 / 12
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        torch.testing.assert_close(z.grad, z.new_tensor([[[0.125, -0.25], [0.125, -0.25]]]))
        self.assertAlmostEqual(uniform_w2(torch.zeros(2, 10, 4)).item(), 1/3)

    def test_covariance_penalties_are_per_view(self):
        rng = torch.Generator().manual_seed(5)
        z = torch.randn(2, 17, 4, dtype=torch.float64, generator=rng)
        z[1] += 2
        offdiag, moments = [], []
        for view in z:
            cov = torch.cov(view.T, correction=0)
            offdiag.append(sum(cov[i, j]**2 for i in range(4) for j in range(4) if i != j) / 12)
            moments.append(view.mean(0).square().mean() + (cov - torch.eye(4).double()/3).square().mean())
        for method, penalties in [("bounded_uniform_cov", offdiag), ("uniform_moments", moments)]:
            torch.testing.assert_close(regularizer(z, method, None), uniform_w2(z) + 4 * sum(penalties)/2)

    def test_original_baselines_and_seed_pairing(self):
        z = torch.randn(2, 13, 4)
        rng = torch.Generator()
        for method, weight in (("sigreg", 0.08), ("moments", 4.0)):
            expected = distribution_loss(z, Setting("easy", method, weight), rng.manual_seed(2))
            torch.testing.assert_close(regularizer(z, method, rng.manual_seed(2)), expected)
        x = torch.randn(12, 32)
        torch.manual_seed(9)
        unbounded = make_encoder("uniform_moments")(x)
        torch.manual_seed(9)
        bounded = make_encoder("bounded_uniform_cov")(x)
        torch.testing.assert_close(bounded, unbounded.tanh())

    def test_bounded_checkpoint_and_alignment_units(self):
        method = "bounded_uniform_cov"
        model = make_encoder(method)
        x = torch.randn(12, 32)
        mixing = torch.eye(10, 32)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "encoder.pt"
            metadata = dict(dataset=DATASET, seed=0, method=method, mixing_sha256=mixing_digest(mixing))
            torch.save(dict(metadata=metadata, model=model.state_dict()), path)
            loaded, _, _ = read_checkpoint(path, 0)
            torch.testing.assert_close(loaded(x), model(x))
            with self.assertRaisesRegex(ValueError, "training mixing coefficients differ"):
                score_checkpoint(path, 0, mixing * 2, out)
            score_checkpoint(path, 0, mixing, out)
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertEqual(metrics["fraction_outside_cube"], [0.] * 4)
            self.assertAlmostEqual(metrics["alignment_unit_variance"], 3 * metrics["alignment"])
            self.assertTrue((out / "response_curves.csv").is_file())
