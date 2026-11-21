"""Controls for the agreed static objective, scale fixing, and paired comparisons."""
import unittest
import numpy as np
import torch
from static_encoder import (DenseEncoder, StructuredEncoder, normalize, reference_stats,
                            student_objective, make_dataset, digest_state, MIN_STD)


class StaticEncoderChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_scale_attack_cannot_reduce_either_normalized_loss(self):
        generator = torch.Generator().manual_seed(4)
        ref = torch.randn(512, 3, generator=generator, dtype=torch.float64)
        a = torch.randn(128, 3, generator=generator, dtype=torch.float64)
        b = a+.1*torch.randn(128, 3, generator=generator, dtype=torch.float64)
        model = StructuredEncoder(14, 3, 8, "cross", 0).double()
        target = torch.randn(128, 8, generator=generator, dtype=torch.float64)
        def values(scale):
            stats = reference_stats(ref*scale)
            ua, ub = normalize(a*scale, stats), normalize(b*scale, stats)
            return ((ua-ub).square().mean(), (model.reconstruct(ua)-target).square().mean())
        base = values(1.)
        for scale in (1e-2, 1e-4, 1e-6):
            for v, expected in zip(values(scale), base):
                torch.testing.assert_close(v, expected, atol=1e-12, rtol=1e-12)
        self.assertLess(float(((a-b)*1e-4).square().mean()), float((a-b).square().mean())*1e-7)

    def test_reference_normalization_and_constant_rejection(self):
        r = torch.randn(1024, 5, dtype=torch.float64)*torch.arange(1, 6)+10
        u = normalize(r, reference_stats(r))
        torch.testing.assert_close(u.mean(0), torch.zeros(5, dtype=torch.float64), atol=1e-13, rtol=0)
        torch.testing.assert_close(u.var(0, unbiased=False), torch.ones(5, dtype=torch.float64), atol=1e-13, rtol=0)
        with self.assertRaises(ValueError):
            reference_stats(torch.ones(32, 3))
        with self.assertRaises(ValueError):
            reference_stats(torch.randn(32, 3)*MIN_STD*1e-4)

    def test_gradients_reach_student_teacher_frozen(self):
        torch.manual_seed(2)
        teacher = DenseEncoder().eval().requires_grad_(False)
        before = digest_state(teacher)
        model = StructuredEncoder(14, 3, 8, "cross", 0)
        old = digest_state(model.backbone)
        a, b, ref = torch.randn(64, 14), torch.randn(64, 14), torch.randn(512, 14)
        with torch.no_grad():
            ta, tb = teacher(a), teacher(b)
        opt = torch.optim.Adam(model.parameters(), lr=.002)
        loss, _ = student_objective(model, a, b, ta, tb, ref)
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.backbone.parameters()), 0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        opt.step()
        self.assertNotEqual(old, digest_state(model.backbone))
        self.assertEqual(before, digest_state(teacher))

    def test_symmetric_loss_uses_other_view_of_same_example(self):
        model = StructuredEncoder(14, 3, 8, "cross", 0)
        a, b, ref = torch.randn(32, 14), torch.randn(32, 14), torch.randn(512, 14)
        ta, tb = torch.randn(32, 8), torch.randn(32, 8)
        loss, parts = student_objective(model, a, b, ta, tb, ref)
        stats = reference_stats(model.backbone(ref))
        ua, ub = normalize(model.backbone(a), stats), normalize(model.backbone(b), stats)
        manual = ((model.reconstruct(ua)-tb).square().mean()+(model.reconstruct(ub)-ta).square().mean())/2
        manual += .1*(ua-ub).square().mean()
        torch.testing.assert_close(loss, manual)

    def test_encoder_initialization_and_nested_squares(self):
        for k in (3, 5):
            models = [StructuredEncoder(14, k, 8, rule, 3) for rule in ("sums", "cross", "squares", "neural")]
            self.assertEqual(len({digest_state(m.backbone) for m in models}), 1)
            u = torch.randn(128, k)
            torch.testing.assert_close(models[1].reconstruct(u), models[2].reconstruct(u))

    def test_known_polynomial_control_and_affine_floor(self):
        rng = np.random.default_rng(1)
        s = rng.uniform(-1, 1, (4096, 3))
        phi = np.column_stack([s, s[:, 0]*s[:, 1], s[:, 0]*s[:, 2], s[:, 1]*s[:, 2]])
        center = phi-phi.mean(0)
        eigen, vectors = np.linalg.eigh(center.T@center/len(s))
        target = center@((vectors/np.sqrt(eigen))@vectors.T)
        u = (s-s.mean(0))/s.std(0)
        uphi = np.column_stack([np.ones(len(u)), u, u[:, 0]*u[:, 1], u[:, 0]*u[:, 2], u[:, 1]*u[:, 2]])
        w = np.linalg.lstsq(uphi, target, rcond=None)[0]
        self.assertLess(np.mean((uphi@w-target)**2), 1e-20)
        _, _, vh = np.linalg.svd(target, full_matrices=False)
        rank3 = target@vh[:3].T@vh[:3]
        self.assertAlmostEqual(float(np.mean((rank3-target)**2)), .5, places=10)

    def test_snapshot_splits_and_measurement_pairing(self):
        a, _ = make_dataset("linear", 1, 512, 256)
        b, _ = make_dataset("nonlinear", 1, 512, 256)
        for split in a:
            np.testing.assert_array_equal(a[split]["factors"], b[split]["factors"])
            s = a[split]["factors"]
            heldout = (s[:, 0] > 0)&(s[:, 1] > 0)
            self.assertTrue(np.all(heldout) if split == "heldout" else not np.any(heldout))
            self.assertEqual(a[split]["a"].shape, a[split]["b"].shape)
            self.assertTrue(all("future" not in key and "next" not in key for key in a[split]))


if __name__ == "__main__":
    unittest.main()
