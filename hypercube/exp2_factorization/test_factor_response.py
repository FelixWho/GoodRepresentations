import csv
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from hypercube.exp2_factorization.factor_response import collect, load_inputs, match, response_matrix, write_results
from hypercube.shared.model import encoder


class FactorResponseTests(unittest.TestCase):
    def setUp(self):
        self.states = torch.tensor(list(product((-1., 1.), repeat=4)))

    def test_flips_in_arbitrary_state_order(self):
        s = self.states.roll(7, dims=0)
        z = torch.stack((3 * s[:, 2], s[:, 0] * s[:, 1], -s[:, 3], s[:, 1]), 1)
        expected = torch.tensor([[0., 2., 0., 0.], [0., 2., 0., 2.],
                                 [6., 0., 0., 0.], [0., 0., 2., 0.]])
        torch.testing.assert_close(response_matrix(s, z), expected)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            response_matrix(s[[0] * 16], z)

    def test_assignment_uses_shares_and_cannot_reuse_a_coordinate(self):
        raw = torch.tensor([[60., 40., 0., 0.], [1., 0., 0., 0.],
                            [0., 0., 1., 0.], [0., 0., 0., 1.]])
        ordered, perm, score = match(raw)
        self.assertEqual(perm, (1, 0, 2, 3))
        self.assertAlmostEqual(score, 0.85)
        torch.testing.assert_close(ordered.sum(1), torch.ones(4))
        self.assertEqual(match(torch.ones(4, 4))[2], 0.25)
        self.assertEqual(match(torch.eye(4))[2], 1.)
        raw[0] *= 1e-10
        ordered, _, score = match(raw)
        self.assertTrue(ordered[0].isnan().all())
        self.assertIsNone(score)

    def test_archived_matrices_and_integration(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "exp2_factorization/per_seed.csv"
            manifest.parent.mkdir()
            panel = root / "seed-0.pt"
            basis = torch.eye(32)
            snapshot = dict(seed=0, geometry="easy", commit="fixture", A=basis[:, :4],
                            B=basis[:, 4:10], alpha=0.15)
            torch.save(snapshot, panel)
            states, clean = load_inputs(panel, 0, "fixture")
            self.assertTrue(torch.equal(clean[:, 4], 0.15 * states[:, 0] * states[:, 1]))
            with self.assertRaises(ValueError):
                load_inputs(panel, 1, "fixture")
            rows = []
            for seed in (0, 1):
                for method, weight in (("sigreg", 0.08), ("moments", 4.0)):
                    run = f"{method}-{seed}"
                    folder = root / "runs" / run
                    folder.mkdir(parents=True)
                    cfg = dict(geometry="easy", method=method, strength=weight, width=4, graph="none",
                               mu=0, seed=seed, commit="fixture", steps=600)
                    (folder / "result.json").write_text(json.dumps(dict(config=cfg, run=run)))
                    model = encoder(4)
                    with torch.no_grad():
                        for p in model.parameters():
                            p.zero_()
                        model[0].weight[:4, :4] = torch.eye(4)
                        model[2].weight[:, :4] = torch.eye(4)
                    torch.save(model.state_dict(), folder / "encoder.pt")
                    rows.append(dict(run=run, **cfg))
            with manifest.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            damaged = dict(snapshot, seed=1)
            del damaged["B"]
            torch.save(damaged, root / "seed-1.pt")
            trials, missing = collect(root, root)
            self.assertEqual(list(trials), [0])
            self.assertEqual(len(missing), 1)
            self.assertIn("seed-1.pt: missing fields ['B']", missing[0])
            self.assertEqual(trials[0]["moments"][-1], 1.)
            write_results(trials, missing, root)
            self.assertGreater((root / "factor_response.png").stat().st_size, 1000)
            report = (root / "results.md").read_text()
            self.assertIn("equal mean", report)
            self.assertIn(missing[0], report)
            with (root / "raw_responses.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 8)
            # A saved clean panel may store its states in a different order.
            torch.save(dict(seed=0, geometry="easy", commit="fixture",
                            states=states.flip([0]), clean=clean.flip([0])), panel)
            other, _ = collect(root, root)
            torch.testing.assert_close(trials[0]["sigreg"][1], other[0]["sigreg"][1])
            panel.unlink()
            available, missing = collect(root, root)
            self.assertFalse(available)
            self.assertIn("seed-0.pt", missing[0])
