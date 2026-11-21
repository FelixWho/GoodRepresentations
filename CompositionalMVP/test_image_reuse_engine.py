"""Development checks for the opaque-code learner, not image experiment data."""

import unittest

import numpy as np
import torch

from image_reuse_engine import (
    BilinearLibrary, ProgramBank, ReuseConfig, enumerate_programs, fit_reuse,
)


class CountingLibrary(BilinearLibrary):
    def __init__(self, *args):
        super().__init__(*args)
        self.scalar_calls_per_row = 0

    def binary(self, op, a, b):
        self.scalar_calls_per_row += op.numel()
        return super().binary(op, a, b)


class ImageReuseEngineChecks(unittest.TestCase):
    def test_grammar_and_actual_execution_respect_call_budget(self):
        programs = enumerate_programs(4, 2, signed=True)
        self.assertEqual(sum(p.calls == 2 for p in programs), 24 * 4 * 2 * 8 * 2)
        self.assertEqual(sum(p.calls == 1 for p in programs), 16 * 2 * 4 * 2)
        self.assertEqual(sum(p.calls == 0 for p in programs), 11)
        self.assertTrue(all(len(set(p.coordinates)) == 3 for p in programs if p.calls == 2))
        model = CountingLibrary(2, ReuseConfig(), 17)
        output = model(torch.randn(7, 4), ProgramBank(programs))
        self.assertEqual(output.shape, (7, 3339))
        self.assertEqual(model.scalar_calls_per_row, sum(p.calls for p in programs))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_privileged_metadata_is_rejected(self):
        task = {"x": np.ones((16, 4)), "y": np.ones((16, 1)), "factors": np.zeros((16, 4))}
        with self.assertRaisesRegex(ValueError, "exactly the keys"):
            fit_reuse([task], [], [task], steps=1, restarts=1)

    def test_query_labels_never_change_frozen_fit_or_routing(self):
        generator = np.random.default_rng(9)
        def task():
            x = generator.normal(size=(48, 4)).astype(np.float32)
            return {"x": x, "y": (x[:, :1] * x[:, 1:2] + x[:, 2:3])}
        train, val, target = [task(), task()], [task()], task()
        options = dict(steps=8, restarts=1, support_sizes=(8,), query_size=24,
                       fit_scratch=False, fit_shuffled=False, validate_every=4)
        first = fit_reuse(train, val, [target], rng=4, **options)
        record = first["test"]["8"]["tasks"][0]
        changed = {"x": target["x"].copy(), "y": target["y"].copy()}
        changed["y"][record["query_indices"]] += 1000
        second = fit_reuse(train, val, [changed], rng=4, **options)
        changed_record = second["test"]["8"]["tasks"][0]
        self.assertEqual(first["library"]["sha256"], second["library"]["sha256"])
        self.assertEqual(first["normalization"], second["normalization"])
        self.assertEqual(record["program_index"], changed_record["program_index"])
        self.assertEqual(record["support_mse"], changed_record["support_mse"])
        self.assertNotEqual(record["reuse"]["mse"], changed_record["reuse"]["mse"])
        self.assertEqual(first["audit"]["target_library_sha256_before"],
                         first["audit"]["target_library_sha256_after"])

    def test_shared_unknown_mechanisms_recover_new_repeated_compositions(self):
        # A transparent development fixture validates the optimizer.  The
        # fitting API gets only signed/permuted observations and scalar labels;
        # this test is never counted as image/factor-discovery evidence.
        generator = np.random.default_rng(12)
        specifications = [(0, 1, 2, 0), (0, 2, 3, 1), (1, 2, 3, 0),
                          (2, 0, 3, 1), (3, 1, 0, 0), (3, 2, 1, 1)]
        def task(specification, n):
            a, b, c, kind = specification
            z = generator.normal(size=(n, 4)).astype(np.float32)
            if kind == 0:
                y = (z[:, a] * z[:, b] + z[:, c]) / np.sqrt(2)
            elif kind == 1:
                y = (z[:, a] + z[:, b]) / np.sqrt(2) * z[:, c]
            elif kind == 2:
                y = ((z[:, a] + z[:, b]) / np.sqrt(2) + z[:, c]) / np.sqrt(2)
            else:
                y = z[:, a] * z[:, b] * z[:, c]
            x = z[:, [2, 0, 3, 1]] * np.array([1, -1, -1, 1], dtype=np.float32)
            return {"x": x, "y": y[:, None]}
        train = [task(specification, 512) for specification in specifications]
        val = [task(specification, 256) for specification in specifications]
        targets = [task((0, 1, 2, 2), 768), task((0, 2, 3, 3), 768)]
        result = fit_reuse(train, val, targets, rng=2, steps=200, restarts=2,
                           support_sizes=(64,), query_size=512,
                           fit_scratch=False, fit_shuffled=False)
        means = result["test"]["64"]["mean"]
        self.assertLess(means["reuse"]["normalized_mse"], 0.02)
        self.assertGreater(means["one_call_frozen"]["normalized_mse"], 0.2)
        self.assertGreater(means["remove_module_0"]["normalized_mse"], 0.2)
        self.assertGreater(means["remove_module_1"]["normalized_mse"], 0.2)
        coefficients = np.asarray(result["library"]["coefficients"])
        np.testing.assert_allclose(np.linalg.norm(coefficients[:, 1:], axis=1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
