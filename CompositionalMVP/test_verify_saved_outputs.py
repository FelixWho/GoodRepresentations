"""CPU-only tests of the independent postrun reader; never run a model."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

import verify_matryoshka_outputs as independent


def positive_records():
    records = {}
    for key, (threshold, direction) in independent.expected_gates().items():
        value = .9 if direction == "lower" else .01
        record = {"values": [value] * 256, "threshold": threshold, "direction": direction}
        if key.endswith(("/numerator", "/aligned_numerator")):
            denominator = key.rsplit("/", 1)[0] + "/denominator"
            records[denominator] = {"values": [1.] * 256, "threshold": None, "direction": "upper"}
            record["ratio_denominator"] = denominator
        records[key] = record
    return records


def comparison_records():
    rng = np.random.default_rng(71)
    pair = ([], [])
    for seed in range(5):
        records = ({}, {})
        for stratum in independent.STRATA:
            for name in independent.CONSUMED:
                for kind in ("native", "built"):
                    base = f"{stratum}/consumed_interaction/{kind}/{name}"
                    denominator = rng.uniform(.5, 3., 256)
                    error = rng.uniform(.05, .20, 256)
                    for method in (0, 1):
                        records[method][base + "/denominator"] = {"values": denominator.tolist()}
                        records[method][base + "/numerator"] = {
                            "values": (denominator * (error + method * (.12 + .002 * seed))).tolist()}
        for method in (0, 1):
            pair[method].append({"primary": {"coverage_complete": True, "composition_pass": False,
                                           "family_records": records[method]}})
    return pair


class IndependentReaderTests(unittest.TestCase):
    def test_import_equality_rejects_tensor_rng_and_metadata_changes(self):
        import torch
        original = {"model": {"w": torch.tensor([1., 2.])},
                    "rng": {"cpu": torch.tensor([7, 9], dtype=torch.uint8)},
                    "optimizer": {"step": 50000}, "data": np.array([2, 4], dtype=np.int64)}
        self.assertEqual(independent.exact_saved_values(original, copy.deepcopy(original)), 2)
        for key in ("model", "rng", "optimizer", "data"):
            changed = copy.deepcopy(original)
            if key == "model": changed["model"]["w"][0] += .01
            elif key == "rng": changed["rng"]["cpu"][1] += 1
            elif key == "optimizer": changed["optimizer"]["step"] -= 1
            else: changed["data"][0] += 1
            with self.assertRaises(ValueError):
                independent.exact_saved_values(original, changed)

    def test_cli_writes_both_artifacts_and_incomplete_is_nonzero(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            result = {"complete": False, "expected_runs": 180, "verified_runs": 0,
                      "inventory_only": True, "runs": [], "paired_comparisons": {}, "issues": []}
            with patch.object(independent, "inspect_campaign", return_value=result), patch(
                    "sys.argv", ["verify", "--out", str(base / "campaign"),
                                 "--output", str(base / "audit.json"), "--inventory-only"]):
                self.assertEqual(independent.main(), 2)
            self.assertFalse(json.loads((base / "audit.json").read_text())["complete"])
            self.assertIn("not certified complete", (base / "audit.md").read_text())

    def test_inventory_is_complete_and_partial_artifacts_never_pass(self):
        manifest = {"families": ["example"], "conditions": ["nested"], "seeds": [0],
                    "data": {"example": {"full_compute_steps": 52205}}, "evaluation_spec": {}}
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            folder = out / "runs" / "example" / "nested" / "seed_0"
            folder.mkdir(parents=True)
            (folder / "last.pt").write_bytes(b"useful partial training state")
            with patch.object(independent, "verify_manifest", return_value=(manifest, "fixture")):
                result = independent.inspect_campaign(out, inventory_only=True)
            self.assertFalse(result["complete"])
            self.assertEqual(result["verified_runs"], 0)
            self.assertEqual(result["runs"][0]["state"], "pending")
            self.assertTrue(result["runs"][0]["partial_checkpoint_present"])
            (folder / "final.pt").write_bytes(b"partial renamed to final")
            (folder / "training_complete.json").write_text(json.dumps({
                "manifest_sha256": "fixture", "family": "example", "condition": "nested",
                "seed": 0, "step": 2500, "budget": 50000,
                "final_sha256": independent.digest(folder / "final.pt")}))
            with patch.object(independent, "verify_manifest", return_value=(manifest, "fixture")):
                result = independent.inspect_campaign(out, inventory_only=True)
            self.assertEqual(result["runs"][0]["state"], "invalid")
            self.assertFalse(result["complete"])

    def test_gate_replay_agrees_with_frozen_grader_and_rejects_tampering(self):
        # Calling a pure aggregation method needs no encoder, model or GPU.
        from matryoshka_evaluate import Evaluator
        engine = object.__new__(Evaluator)
        engine.records = positive_records()
        engine.bootstrap, engine.repeats, engine.contexts = 2000, 16, 8
        engine.families, engine.width, engine.batch_size = 256, 64, 128
        engine.calibration_completed = True
        engine.calibration_sizes = (4096, 2048, 4096)
        section = engine.finalize()
        self.assertTrue(section["composition_pass"])
        recalculated = independent.verify_metric_table(section, require_gates=True, all_intervals=True)
        self.assertTrue(all(recalculated[k]["passed"] for k in independent.expected_gates()))
        missing = copy.deepcopy(section)
        key = next(iter(independent.expected_gates()))
        del missing["family_records"][key]
        del missing["metrics"][key]
        with self.assertRaisesRegex(ValueError, "Missing required"):
            independent.verify_metric_table(missing, require_gates=True)
        changed = copy.deepcopy(section)
        changed["metrics"][key]["passed"] = False
        with self.assertRaisesRegex(ValueError, "Incorrect passed"):
            independent.verify_metric_table(changed, require_gates=True)
        damaged = copy.deepcopy(section)
        ratio = next(k for k in damaged["family_records"] if k.endswith("/numerator"))
        denominator = damaged["family_records"][ratio]["ratio_denominator"]
        damaged["family_records"][denominator]["values"][0] = 0.
        with self.assertRaises(ValueError):
            independent.verify_metric_table(damaged, require_gates=True)

    def test_ratio_bootstrap_resamples_paired_numerator_and_denominator(self):
        key = "new_combinations/consumed_interaction/native/A/numerator"
        den = "d"
        records = {den: {"values": np.linspace(.1, 2, 256).tolist()},
                   key: {"values": (np.linspace(.1, 2, 256) * .3).tolist(),
                         "ratio_denominator": den, "threshold": .25, "direction": "upper"}}
        result = independent.recompute_metric(key, records[key], records)
        self.assertAlmostEqual(result["mean"], .3, places=12)
        self.assertAlmostEqual(result["lower95"], .3, places=12)
        self.assertAlmostEqual(result["upper95"], .3, places=12)
        self.assertFalse(result["passed"])

    def test_paired_comparison_matches_report_without_creating_composition(self):
        from matryoshka_report import comparison
        nested, control = comparison_records()
        result = independent.independent_comparison(nested, control)
        expected = comparison(nested, control)
        for field in ("mean_control_minus_nested", "paired95", "per_seed"):
            np.testing.assert_allclose(result[field], expected[field], atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(result["mean_control_minus_nested"], .124)
        self.assertTrue(result["improvement_gate"])
        self.assertEqual(result["nested_composition_passes"], 0)
        with self.assertRaises(ValueError):
            independent.independent_comparison(nested[:4], control[:4])

    def test_logged_saturation_and_rank_are_descriptive_not_new_thresholds(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            rows = []
            for step in range(250, 2501, 250):
                row = {"step": step, "loss": 1., "prefix_losses": {str(k): 1. for k in (8, 16, 32, 64)},
                       "training_seconds": float(step)}
                if step == 2500:
                    row["diagnostics"] = {
                        "step": step, "port_abs_max": 1., "prefix_errors": {"8": 0., "16": 0., "32": 0.},
                        "norms": {"cells": [], "head_row_l1_max": 10., "head_bias_abs_max": 5.},
                        "reader_gradient_norm": 0., "cell_gradient_norm": 0.,
                        "reader_tanh_saturation_fraction": 1., "root_variance": 0., "root_effective_rank": 1.}
                    row["projection"] = {"cell_projection_l2": [], "head_projection_l2": 0.}
                rows.append(row)
            (folder / "training.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
            result = independent.inspect_logs(folder, "direct", 2500)
            self.assertEqual(result["zero_reader_gradient_checkpoints"], 1)
            self.assertEqual(result["descriptive_series"]["reader_tanh_saturation_fraction"][0]["value"], 1.)
            rows[-1]["diagnostics"]["prefix_errors"]["8"] = .1
            (folder / "training.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
            with self.assertRaisesRegex(ValueError, "Prefix identity"):
                independent.inspect_logs(folder, "direct", 2500)


if __name__ == "__main__":
    unittest.main()
