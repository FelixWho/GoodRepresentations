import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from blockwise.exp1_contract.metrics import contract_metrics
from blockwise.exp2_cifar.probes import stratified_indices
from blockwise.exp4_ablations.run import grid
from blockwise.shared.config import Config
from blockwise.shared.objective import objective
from common.sigreg import sigreg


class ProtocolTests(unittest.TestCase):
    def test_full_and_one_block_match_in_value_and_gradient_at_128(self):
        z = torch.randn(2, 12, 128, generator=torch.Generator().manual_seed(8)).requires_grad_()
        base = Config("laplace", projections=32)
        def result(cfg):
            loss, _ = objective(z, cfg, torch.Generator().manual_seed(3))
            return loss, torch.autograd.grad(loss, z)[0]
        full = result(base)
        block = result(replace(base, method="block", block=128))
        for left, right in zip(full, block):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_equal_total_projection_budget(self):
        z = torch.zeros(2, 4, 128)
        for b in (4, 8, 16, 32, 64, 128):
            cfg = Config("laplace", method="block", block=b)
            with patch("blockwise.shared.objective.sigreg", wraps=sigreg) as sliced:
                objective(z, cfg)
            sliced.assert_called_once()
            self.assertEqual(sliced.call_args.kwargs["block_size"], b)
            self.assertEqual(sliced.call_args.args[1] * (128 // b), 256)
        with self.assertRaises(ValueError):
            replace(cfg, block=4, projections=31)

    def test_moment_contract_and_weight_normalization(self):
        # Paired +/- basis vectors give exact zero mean and identity sample covariance.
        d = 8
        samples = torch.cat([torch.eye(d), -torch.eye(d)]) * ((2*d - 1) / 2) ** 0.5
        z = samples.repeat(2, 1, 1)
        cfg = Config("laplace", method="moments", dim=d, mean_weight=2, covariance_weight=3)
        loss, _ = objective(z, cfg)
        self.assertLess(loss.item(), 1e-10)
        shifted, _ = objective(2*z + 1, cfg)
        self.assertAlmostEqual(shifted.item(), 2 + 3*9/d, places=5)

    def test_known_gaussian_and_collapsed_contracts(self):
        cfg = Config("laplace", dim=16, eval_projections=32)
        z = torch.randn(256, 16, generator=torch.Generator().manual_seed(1))
        good, _ = contract_metrics(z, cfg, 20)
        collapsed, _ = contract_metrics(torch.zeros_like(z), cfg, 20)
        for metric in ("sw2_b8", "mmd2_0.5_b8", "mmd2_1_b8", "mmd2_2_b8", "cov_error_b8"):
            self.assertLess(good[metric], collapsed[metric])
            self.assertEqual(good["floor_" + metric], collapsed["floor_" + metric])
        self.assertEqual(collapsed["effective_rank"], 0)
        self.assertAlmostEqual(collapsed["cov_error_b8"], 1, places=5)

    def test_few_label_counts_and_pairing(self):
        labels = torch.arange(100).repeat_interleave(450)
        for fraction, expected in ((0.01, 450), (0.1, 4500)):
            ids = stratified_indices(labels, fraction, 42)
            self.assertEqual(len(ids.unique()), expected)
            counts = labels[ids].bincount()
            self.assertEqual(len(counts), 100)
            self.assertLessEqual(int(counts.max() - counts.min()), 1)
            torch.testing.assert_close(ids, stratified_indices(labels, fraction, 42))

    def test_ablation_grid(self):
        configs = list(grid())
        self.assertEqual(len(configs), len(set(configs)))
        for dataset in ("laplace", "cifar100"):
            same_weight = [c for c in configs if c.dataset == dataset and c.weight == 0.05]
            blocks = {c.block for c in same_weight if c.method == "block"}
            penalties = {c.mu for c in same_weight if c.block == 8 and c.method in ("block", "block_cov")}
            self.assertEqual(blocks, {4, 8, 16, 32, 64, 128})
            self.assertEqual(penalties, {0, 0.1, 0.3, 1, 3})
