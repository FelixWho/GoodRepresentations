import unittest
from itertools import product

import torch

from hypercube.shared.evaluation import edge_scores, evaluate_contract, factor_scores
from hypercube.shared.model import local_loss, neighbors, observations, parity_loss


class HypercubeTests(unittest.TestCase):
    def test_pairwise_balanced_mixture(self):
        ab = torch.tensor(list(product((-1., 1.), repeat=2)))
        z = torch.cat([ab, ab.prod(1, keepdim=True)], dim=1)
        torch.testing.assert_close(z.T @ z / 4, torch.eye(3))
        self.assertEqual(z.mean(0).abs().sum(), 0)
        self.assertAlmostEqual(parity_loss(z).item(), 1/7)
        self.assertEqual(parity_loss(ab).item(), 0)
        self.assertEqual(evaluate_contract(z, z)[0]["occupancy"], 4)

    def test_known_probe_interaction(self):
        labels = torch.tensor(list(product((-1., 1.), repeat=4)))
        mixed = labels.clone()
        mixed[:, 1] *= mixed[:, 0]
        scores, _ = factor_scores(mixed, mixed, labels)
        self.assertAlmostEqual(scores["coordinate"], .875)
        self.assertEqual(scores["quadratic"], 1.)
        exact, _ = factor_scores(-labels.roll(1,1), -labels.roll(1,1), labels)
        self.assertEqual(exact["coordinate"], 1.)

    def test_graphs_and_vertex_distances(self):
        for geometry, expected in (("easy",1.),("hard",.75)):
            s, x, _ = observations(geometry, 0)
            oracle = neighbors("oracle", x, s, 0, 0)
            knn = neighbors("knn", x, None, 0, 0)
            scores, hist = edge_scores(s, oracle, knn)
            self.assertEqual(hist[1], 1)
            self.assertEqual(scores["precision"], expected)
            self.assertEqual(scores["recall"], expected)
            bad = neighbors("corrupted", x, s, .25, 0)
            self.assertTrue((bad.sum(1)==4).all())
            self.assertFalse(bad.diagonal().any())
            self.assertEqual((bad & oracle).sum(), 48)
            edges = bad.nonzero()
            torch.testing.assert_close(local_loss(s,edges,"l1"),local_loss(s,edges,"l2"))
