import unittest

import torch

from blockwise.loss import blockwise_loss, cross_block_covariance
from common.sigreg import sigreg


class BlockwiseLossTests(unittest.TestCase):
    def test_permuting_samples_in_one_block_preserves_pure_loss(self):
        torch.manual_seed(0)
        z = torch.randn(2, 32, 4)
        shuffled = z.clone()
        shuffled[:, :, 2:] = z[:, torch.randperm(32), 2:]
        torch.manual_seed(1)
        original = blockwise_loss(z, block_size=2)
        torch.manual_seed(1)
        torch.testing.assert_close(blockwise_loss(shuffled, block_size=2), original)

    def test_single_block_matches_full_sigreg(self):
        torch.manual_seed(0)
        z = torch.randn(2, 32, 4)
        torch.manual_seed(1)
        expected = sigreg(z)
        torch.manual_seed(1)
        actual = blockwise_loss(z, block_size=4, sigreg_weight=1, covariance_weight=1)
        torch.testing.assert_close(actual, expected)

    def test_covariance_counts_only_cross_block_pairs(self):
        x = torch.tensor([-1., -1., 1., 1.])
        y = torch.tensor([-1., 1., -1., 1.])
        separate = torch.stack([x, x, y, y], dim=-1)
        repeated = torch.stack([x, x, x, x], dim=-1)
        self.assertEqual(cross_block_covariance(separate, 2).item(), 0.)
        torch.testing.assert_close(cross_block_covariance(repeated, 2), x.var().square())
