import itertools
import math
import unittest

import torch
from torch import nn

from block_local_proxy.loss import BlockLocalPredictor
from common.coordinate_groups import choose_groups
from common.sigreg import sigreg
from conditional.loss import ConditionalInnovations
from energy.loss import helmert, regularizer as energy
from interaction.loss import regularizer as interaction
from kwise2.loss import regularizer as kwise2
from .objectives import METHODS, Objective, settings


def rng(seed=17):
    return torch.Generator().manual_seed(seed)


class LossTests(unittest.TestCase):
    def test_all_objectives_use_actual_batch_size_and_propagate_gradients(self):
        for dim, n in ((6, 128), (32, 80)):
            for name in METHODS:
                with self.subTest(dim=dim, method=name):
                    z = torch.randn(2, n, dim, generator=rng(), requires_grad=True)
                    obj = Objective(name, dim, settings(name, dim))
                    base, reg = obj(z, rng(2), rng(3), rng(3))
                    if name != "block_local_proxy":
                        torch.testing.assert_close(base, (z[0] - z[1]).square().mean() / 4)
                    (base + 0.05 * reg).backward()
                    for p in (z, *obj.parameters()):
                        self.assertTrue(p.grad.isfinite().all())
                    self.assertGreater(z.grad.abs().sum().item(), 0)

    def test_pair_selection_and_single_group_sigreg(self):
        stream = rng()
        first = choose_groups(32, 2, 32, stream)
        self.assertEqual(first, sorted(set(first)))
        self.assertTrue(all(i < j for i, j in first))
        self.assertNotEqual(first, choose_groups(32, 2, 32, stream))
        self.assertEqual(choose_groups(6, 2, 15, rng()), list(itertools.combinations(range(6), 2)))
        z = torch.randn(2, 80, 2, generator=rng(4))
        torch.testing.assert_close(kwise2(z, 1, 8, rng(), rng()), sigreg(z, 8, generator=rng()))
        # Copying a Gaussian keeps each marginal normal and violates the pair target.
        x = torch.randn(2, 2048, 2, generator=rng(4))
        self.assertGreater(kwise2(x[..., [0, 0]], 1, 16, rng(), rng()).item(),
                           5 * kwise2(x, 1, 16, rng(), rng()).item())

    def test_gaussian_magnitudes_with_sign_parity(self):
        x = torch.randn(2, 4096, 3, generator=rng(2))
        x[..., 2] = x[..., 2].abs() * x[..., 0].sign() * x[..., 1].sign()
        pair_loss = kwise2(x, 3, 16, rng(), rng())
        self.assertLess(pair_loss.item(), 4)
        self.assertGreater(sigreg(x, 64, generator=rng()).item(), 4 * pair_loss.item())

    def test_interaction_raw_moments_and_parity(self):
        x = torch.randn(2, 40, 4, generator=rng()) + 0.7
        columns = [x[..., i] * x[..., j] for i, j in itertools.combinations(range(4), 2)]
        f = torch.cat([x, torch.stack(columns, dim=-1)], dim=-1)
        raw = (f.transpose(1, 2) @ f) / 40
        off = raw[..., ~torch.eye(10, dtype=torch.bool)]
        expected = f.mean(1).square().mean() + (raw.diagonal(dim1=1, dim2=2)-1).square().mean() + off.square().mean()
        torch.testing.assert_close(interaction(x, 1, rng()), expected)
        signs = torch.tensor(list(itertools.product((-1., 1.), repeat=4))).expand(2, -1, -1).clone()
        self.assertEqual(interaction(signs, 1, rng()).item(), 0)
        signs[..., 2] = signs[..., 0] * signs[..., 1]
        self.assertGreater(interaction(signs, 1, rng()).item(), 0.05)
        gaussian = torch.randn(2, 8192, 4, generator=rng())
        self.assertLess(interaction(gaussian, 1, rng()).item(), 0.02)

    def test_energy_targets_and_allowed_block_directions(self):
        for blocks in (3, 4):
            q = helmert(blocks, "cpu", torch.float32)
            torch.testing.assert_close(q @ q.T, torch.eye(blocks - 1))
            torch.testing.assert_close(q.sum(1), torch.zeros(blocks - 1))
        x = torch.randn(2, 8192, 3, 2, generator=rng())
        radius = x.norm(dim=-1, keepdim=True)
        same_fraction = x / radius * x.flatten(-2).norm(dim=-1)[:, :, None, None] / math.sqrt(3)
        fixed_axis = torch.cat((radius * x[..., :1].sign(), torch.zeros_like(radius)), dim=-1)
        def loss(blocks):
            return energy(blocks.flatten(-2), 2, 32, rng(87)).item()
        self.assertLess(loss(x), 0.03)
        self.assertLess(loss(radius * x.sign() / math.sqrt(2)), 0.03)
        for wrong in (x * 0, same_fraction, fixed_axis):
            self.assertGreater(loss(wrong), 0.3)

    def test_conditional_recovers_quadratic_innovations_and_enforces_masks(self):
        e = torch.randn(2, 100, 3, generator=rng())
        module = ConditionalInnovations(3)
        torch.testing.assert_close(module.innovations(e), e)
        c = math.sqrt(0.75 / 2)
        z = e.clone()
        z[..., 1] = c * (e[..., 0].square() - 1) + 0.5 * e[..., 1]
        with torch.no_grad():
            module.quadratic[0, 0] = c
            module.bias[0] = -c
            module.sigma2_tail.copy_(torch.tensor([-1., 4.]))
            module.project_parameters()
            module.linear[~module.linear_mask] = 123
            module.quadratic[~module.quadratic_mask] = 123
        torch.testing.assert_close(module.sigma2_tail, torch.tensor([0.25, 1.0]))
        torch.testing.assert_close(module.innovations(z), e, atol=1e-6, rtol=1e-5)
        module(z, 16, rng()).backward()
        self.assertGreater(module.quadratic.grad[0, 0].abs().item(), 0)
        self.assertEqual(module.quadratic.grad[~module.quadratic_mask].abs().sum().item(), 0)
        with torch.no_grad():
            module.bias.zero_()
            module.quadratic.zero_()
            module.linear[0, 0] = 1
        z[..., 1] = z[..., 0]
        self.assertEqual(module.innovations(z)[..., 1].abs().max().item(), 0)

    def test_predictor_block_isolation_and_identity_scale(self):
        x = torch.randn(4, 6, generator=rng(), requires_grad=True)
        predictor = BlockLocalPredictor(6, 2)
        y = predictor(x)
        changed = x.detach().clone()
        changed[:, 2:4] += 1
        other = [0, 1, 4, 5]
        self.assertTrue(torch.equal(y[:, other], predictor(changed)[:, other]))
        for j in range(6):
            gradient = torch.autograd.grad(y[:, j].sum(), x, retain_graph=True)[0]
            self.assertEqual(gradient[:, torch.arange(6) // 2 != j // 2].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            predictor(x, torch.zeros(4, 1))
        self.assertEqual(BlockLocalPredictor(6, 2, 1)(x, torch.zeros(4, 1)).shape, x.shape)
        z = torch.stack((x.detach(), x.detach() + 1))
        single = BlockLocalPredictor(6, 6)
        single.blocks[0] = nn.Identity()
        base, reg = single.loss_terms(z, 32, rng())
        torch.testing.assert_close(base, (z - z.mean(0)).square().mean())
        torch.testing.assert_close(reg, sigreg(z, 32, generator=rng()))
