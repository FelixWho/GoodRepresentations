#!/usr/bin/env python3
"""Independent CPU-only replay of saved campaign evidence.

Never imports the scientific implementation, instantiates/evaluates a model,
fits probes, or uses the GPU. Campaign inputs are read-only; only an explicit
separate verification artifact is written. Partial checkpoints cannot pass.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import pickle
from pathlib import Path
import sys
import time
import numpy as np

PROPOSAL = "3fdd1acdde6015a0133cae9524e74aa1495a60815606b679c64497f29d7c8ecc"
STRATA = ("new_combinations", "contexts", "larger_count")
COMPOUNDS = ("A", "B", "C1", "C2", "C", "P", "G")
CONSUMED = ("A", "B", "P", "C")
PARENTS = {"A": ("P", "G"), "B": ("P", "G"), "P": ("G",), "C": ("G",)}
SUPPORT = {"A": (0, 1), "B": (2, 3), "C1": (4, 5), "C2": (6, 7),
           "C": (4, 5, 6, 7), "P": (0, 1, 2, 3), "G": tuple(range(8))}


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def identity(record, expected):
    for key, value in expected.items():
        demand(record.get(key) == value, f"Identity mismatch: {key}")


def close(actual, expected, label, atol=2e-10, rtol=2e-8):
    demand(np.isfinite(actual) and np.isfinite(expected), f"Nonfinite {label}")
    demand(bool(np.isclose(actual, expected, atol=atol, rtol=rtol)),
           f"{label}: saved {actual}, independently recomputed {expected}")


def expected_gates():
    result = {}
    for stratum in STRATA:
        for i in range(8):
            result[f"{stratum}/native/primitive_{i}"] = (.20, "upper")
        for name in COMPOUNDS:
            for assay, threshold, direction, suffix in (
                    ("native", .20, "upper", ""), ("recombined", .25, "upper", ""),
                    ("recombined_excess", .05, "upper", ""),
                    ("local_interaction", .25, "upper", "/numerator"),
                    ("local_anchored", .75, "lower", "/numerator"),
                    ("local_anchored", .10, "absolute_upper", "/aligned_numerator")):
                result[f"{stratum}/{assay}/{name}{suffix}"] = (threshold, direction)
            for side in (0, 1):
                result[f"{stratum}/child_necessity/{name}/{side}"] = (.10, "lower")
        for name in CONSUMED:
            result[f"{stratum}/consumed_anchored/{name}/numerator"] = (.75, "lower")
            result[f"{stratum}/consumed_anchored/{name}/aligned_numerator"] = (.10, "absolute_upper")
            for kind in ("native", "built"):
                result[f"{stratum}/consumed_value/{kind}/{name}"] = (.25, "upper")
                result[f"{stratum}/consumed_interaction/{kind}/{name}/numerator"] = (.25, "upper")
                for parent in PARENTS[name]:
                    for changed in (False, True):
                        result[f"{stratum}/transfer/{kind}/{name}/{parent}/{changed}"] = (.25, "upper")
                        result[f"{stratum}/transfer_excess/{kind}/{name}/{parent}/{changed}"] = (.05, "upper")
    demand(len(result) == 408, "Independent gate inventory incomplete")
    return result


def metric_seed(key):
    raw = hashlib.sha256(("bootstrap|" + key).encode()).digest()
    return int.from_bytes(raw[:8], "little") % (2**32)


def recompute_metric(key, item, records, draws=2000, interval=True):
    values = np.asarray(item["values"], dtype=np.float64)
    demand(values.ndim == 1 and len(values) == 256 and np.isfinite(values).all(),
           f"Malformed configuration-family values: {key}")
    denominator = None
    if "ratio_denominator" in item:
        denominator = np.asarray(records[item["ratio_denominator"]]["values"], dtype=np.float64)
        demand(denominator.shape == values.shape and np.isfinite(denominator).all()
               and (denominator > 0).all(), f"Invalid denominator: {key}")
    estimate = float(values.mean() if denominator is None else values.sum() / denominator.sum())
    result = {"mean": estimate, "threshold": item["threshold"],
              "direction": item["direction"], "families": len(values)}
    if not interval:
        return result
    indices = np.random.default_rng(metric_seed(key)).integers(0, 256, (draws, 256))
    samples = (values[indices].mean(1) if denominator is None
               else values[indices].sum(1) / denominator[indices].sum(1))
    lo, hi = np.quantile(samples, [.05, .95])
    bound = (np.quantile(np.abs(samples), .95) if item["direction"] == "absolute_upper"
             else lo if item["direction"] == "lower" else hi)
    threshold = item["threshold"]
    passed = (threshold is None or (bound >= threshold if item["direction"] == "lower"
                                   else bound <= threshold))
    result.update(lower95=float(lo), upper95=float(hi), gate_bound=float(bound), passed=bool(passed))
    return result


def verify_metric_table(section, require_gates=False, all_intervals=False):
    records, metrics = section["family_records"], section["metrics"]
    demand(set(records) == set(metrics), "Family records and metric keys differ")
    gates = expected_gates() if require_gates else {}
    demand(set(gates) <= set(records), "Missing required composition assays")
    for key, (threshold, direction) in gates.items():
        item = records[key]
        demand(item["threshold"] == threshold and item["direction"] == direction, f"Changed gate: {key}")
        if key.endswith(("/numerator", "/aligned_numerator")):
            demand(item.get("ratio_denominator") == key.rsplit("/", 1)[0] + "/denominator",
                   f"Wrong denominator link: {key}")
    recalculated = {}
    for key, item in records.items():
        exact = recompute_metric(key, item, records, interval=all_intervals or key in gates)
        saved = metrics[key]
        for field in ("mean", "lower95", "upper95", "gate_bound"):
            if field in exact:
                close(saved[field], exact[field], key + "/" + field)
        for field in ("threshold", "direction", "families", "passed"):
            if field in exact:
                demand(saved.get(field) == exact[field], f"Incorrect {field}: {key}")
        recalculated[key] = exact
    return recalculated


def verify_calibration(calibration, recursive, width):
    demand(calibration["recursive"] == recursive, "Wrong calibration interface")
    if recursive:
        candidates = calibration["selection_candidates"]
        tuples = [tuple(int(c.get(str(i), c.get(i))) for i in range(8)) for c in candidates]
        demand(len(tuples) == len(set(tuples)) == 256 and tuples == sorted(tuples),
               "Wrong assignment inventory or tie-breaking order")
        for leaves in tuples:
            demand(len(set(leaves)) == 8 and all(16 <= leaf < 32 for leaf in leaves), "Invalid primitive assignment")
            for name, ids in SUPPORT.items():
                demand(len({leaves[i] // len(ids) for i in ids}) == 1, f"Assignment violates {name} subtree")
        costs = np.asarray(calibration["selection_costs"], dtype=float)
        demand(costs.shape == (256,) and np.isfinite(costs).all(), "Malformed assignment costs")
        chosen = int(np.argmin(costs))
        demand(calibration["selected_index"] == chosen, "Assignment not source-cost argmin")
        assignment = calibration["assignment"]
        demand(tuple(int(assignment.get(str(i), assignment.get(i))) for i in range(8)) == tuples[chosen],
               "Selected assignment differs")
        for name, ids in SUPPORT.items():
            demand(calibration["nodes"][name] == tuples[chosen][ids[0]] // len(ids), "Internal node differs")
        probes = calibration["primitive_probes"] + list(calibration["compound_probes"].values())
        demand(len(calibration["primitive_probes"]) == 8
               and set(calibration["compound_probes"]) == set(COMPOUNDS), "Missing source probes")
    else:
        probes = calibration["probes"]
        demand(len(probes) == 15 and calibration["probe_sources"] == {
            "primitive_fit": 4096, "compound_fit": 4096, "assignment": "not applicable"},
            "Direct source calibration differs")
    for probe in probes:
        weight = np.asarray(probe["weight"], dtype=float)
        demand(weight.shape == (width,) and np.isfinite(weight).all(), "Invalid probe weight")
        demand(np.abs(weight).sum() <= 10 + 1e-6 and abs(probe["bias"]) <= 5 + 1e-6, "Probe exceeds constraint")
        demand(np.isfinite(probe["target_mean"]) and np.isfinite(probe["target_std"])
               and probe["target_std"] > 0 and 0 <= probe["kkt_residual"] < 1e-7, "Probe did not converge")


def verify_evaluation(record, manifest, run_identity, checkpoint_digest):
    identity(record, run_identity | {"checkpoint_sha256": checkpoint_digest})
    demand(record["evaluation_spec"] == manifest["evaluation_spec"], "Evaluation protocol changed")
    recursive = record["condition"] != "direct"
    primary = record["primary"]
    demand(primary["calibration_completed"] and primary["calibration_sizes"] == [4096, 2048, 4096],
           "Source calibration incomplete")
    verify_calibration(record["calibration"], recursive, 64)
    table = verify_metric_table(primary, require_gates=recursive, all_intervals=True)
    if recursive:
        demand(primary["coverage_complete"] and not primary["diagnostic_only"]
               and not primary["missing_required_metrics"] and not primary["malformed_required_metrics"],
               "Required full-width composition coverage incomplete")
        passed = all(table[k]["passed"] for k in expected_gates())
        demand(primary["composition_pass"] == passed, "Incorrect final composition pass")
    else:
        demand(set(table) == {f"{s}/direct_quantity/{i}" for s in STRATA for i in range(15)}
               and not primary["composition_pass"], "Invalid direct-control scope")
        passed = False
    demand(set(record["secondary_native_budgets"]) == {"8", "16", "32"}, "Missing prefix curves")
    demand(set(record["noise_native_diagnostics"]) == {"0.0", "0.025", "0.1"}, "Missing noise curves")
    sections = [(record["primary_native_diagnostics"], .05)]
    for width, section in record["secondary_native_budgets"].items():
        verify_calibration(section["calibration"], recursive, int(width))
        sections.append((section, .05))
    sections += [(section, float(key)) for key, section in record["noise_native_diagnostics"].items()]
    for section, eta in sections:
        demand(section["eta"] == eta and not section["composition_pass"], "Native-only scope differs")
        metrics = verify_metric_table(section)
        for stratum in STRATA:
            for key in ("reconstruction", "constant_reconstruction"):
                demand(f"{stratum}/{key}" in metrics, "Missing native reconstruction baseline")
    return {"composition_pass": passed, "required_gates": 408 if recursive else 0,
            "failed_gates": [k for k in expected_gates() if recursive and not table[k]["passed"]],
            "all_primary_metrics_recomputed": len(table), "secondary_sections_verified": len(sections)}


def verify_norms(norms):
    demand(norms["head_row_l1_max"] <= 10 + 2e-5 and norms["head_bias_abs_max"] <= 5 + 1e-6,
           "Prediction head bound violated")
    for cell in norms["cells"]:
        demand(cell["combined_row_l1_max"] <= 1 + 2e-6
               and cell["product_row_l1_max"] <= 1 + 2e-6, "Cell bound violated")


def exact_saved_values(left, right, location="checkpoint"):
    """Independent bit-exact recursion; no model construction or training."""
    import torch
    if torch.is_tensor(left):
        demand(torch.is_tensor(right) and left.dtype == right.dtype and left.shape == right.shape
               and torch.equal(left, right), "Imported tensor differs: " + location)
        return 1
    demand(type(left) is type(right), "Imported value type differs: " + location)
    if isinstance(left, dict):
        demand(left.keys() == right.keys(), "Imported keys differ: " + location)
        return sum(exact_saved_values(left[k], right[k], location + "/" + str(k)) for k in left)
    if isinstance(left, (list, tuple)):
        demand(len(left) == len(right), "Imported sequence differs: " + location)
        return sum(exact_saved_values(a, b, location + "/" + str(i)) for i, (a, b) in enumerate(zip(left, right)))
    if isinstance(left, np.ndarray):
        demand(left.dtype == right.dtype and np.array_equal(left, right), "Imported array differs: " + location)
    else:
        demand(left == right, "Imported value differs: " + location)
    return 0


def verify_import(path, state, manifest):
    import torch
    provenance = state.get("import_provenance")
    if provenance is None:
        return None
    old_manifest_path = Path(provenance["source_manifest"])
    original_path = Path(provenance["source_checkpoint"])
    demand(digest(old_manifest_path) == provenance["source_manifest_sha256"], "Import source manifest changed")
    demand(digest(original_path) == provenance["source_checkpoint_sha256"], "Import source checkpoint changed")
    demand(state["manifest_sha256"] == provenance["destination_manifest_sha256"], "Import destination manifest differs")
    old_manifest = read_json(old_manifest_path)
    old_admission = read_json(old_manifest_path.parent / "audit_acceptance.json")
    demand(old_admission["status"] == "accepted"
           and old_admission["manifest_sha256"] == provenance["source_manifest_sha256"]
           and old_admission["code_hashes"] == old_manifest["code_hashes"], "Import source lacks exact-manifest admission")
    allowed = {"created_utc", "code_hashes", "evaluation_spec"}
    demand(old_manifest.keys() == manifest.keys(), "Import manifest schema changed")
    for key in set(manifest) - allowed:
        demand(old_manifest[key] == manifest[key], "Import changes training/runtime settings: " + key)
    old_spec, new_spec = old_manifest["evaluation_spec"], manifest["evaluation_spec"]
    demand(old_spec.keys() == new_spec.keys(), "Import evaluation schema changed")
    for key in set(old_spec) - {"probe_solver"}:
        demand(old_spec[key] == new_spec[key], "Import changes evaluation semantics: " + key)
    demand(new_spec["probe_solver"] == old_spec["probe_solver"].replace(
               "max20000", "max200000; recompute final residual before unchanged1e-7 acceptance")
           and "max20000" in old_spec["probe_solver"], "Unexpected solver correction")
    demand(provenance["original_probe_solver"] == old_spec["probe_solver"]
           and provenance["corrected_probe_solver"] == new_spec["probe_solver"], "Solver provenance differs")
    changed = {key for key in old_manifest["code_hashes"]
               if old_manifest["code_hashes"][key] != manifest["code_hashes"].get(key)}
    demand(changed == {"matryoshka_evaluate.py"} and old_manifest["code_hashes"].keys() == manifest["code_hashes"].keys(),
           "Import changes scientific sources beyond the evaluator")
    for name, expected in old_manifest["code_hashes"].items():
        demand(digest(old_manifest_path.parent / "sources" / name) == expected, "Original frozen source changed")
    original = torch.load(original_path, map_location="cpu", weights_only=False)
    identity(original, {"manifest_sha256": provenance["source_manifest_sha256"],
                        "family": state["family"], "condition": state["condition"],
                        "seed": state["seed"], "step": state["step"], "budget": state["budget"]})
    candidate = {key: value for key, value in state.items() if key != "import_provenance"}
    candidate["manifest_sha256"] = provenance["source_manifest_sha256"]
    tensors = exact_saved_values(original, candidate)
    for log in (original_path.parent / "training.jsonl", Path(path).parent / "training.jsonl"):
        demand(digest(log) == provenance["source_training_log_sha256"], "Imported training log differs")
    original_done = read_json(original_path.parent / "training_complete.json")
    imported_done = read_json(Path(path).parent / "training_complete.json")
    demand(original_done["final_sha256"] == provenance["source_checkpoint_sha256"], "Original completion digest differs")
    demand(imported_done["import_provenance"] == provenance and imported_done["final_sha256"] == digest(path),
           "Imported completion provenance differs")
    restored_done = {key: value for key, value in imported_done.items() if key != "import_provenance"}
    restored_done.update(manifest_sha256=original_done["manifest_sha256"], final_sha256=original_done["final_sha256"])
    exact_saved_values(original_done, restored_done, "completion")
    return {"source_manifest_sha256": provenance["source_manifest_sha256"],
            "source_checkpoint_sha256": provenance["source_checkpoint_sha256"],
            "exactly_equal_tensor_fields": tensors, "all_nonprovenance_values_exact": True,
            "training_log_and_completion_exact_except_provenance": True,
            "sole_scientific_change": "Source probe solver maximum iterations 20000 to 200000; recompute residual at returned iterate."}


def checkpoint_state(path, expected, manifest):
    import torch
    demand(torch.__version__ == manifest["torch"], "Use the frozen isolated PyTorch runtime")
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=False)
    identity(state, expected)
    config = state["model_config"]
    identity(config, {"condition": expected["condition"], "seed": expected["seed"],
                      "input_dim": manifest["data"][expected["family"]]["input_dim"],
                      "ports": 16, "width": 64, "eta": .05})
    objective = "full" if expected["condition"] in ("full", "full_compute") else "nested"
    demand(state["objective"] == objective, "Wrong checkpoint objective")
    tensors = state["model"]
    for key, value in tensors.items():
        demand(value.device.type == "cpu" and bool(torch.isfinite(value).all()), "Nonfinite checkpoint: " + key)
    norms = {"cells": [], "head_row_l1_max": float(tensors["head.weight"].abs().sum(-1).max()),
             "head_bias_abs_max": float(tensors["head.bias"].abs().max())}
    names = sorted({key.split(".")[1] for key in tensors if key.startswith("cells.")})
    for name in names:
        prefix = "cells." + name + "."
        rows, columns = tensors[prefix + "row"], tensors[prefix + "col"]
        demand(torch.equal(torch.stack((rows, columns)), torch.tril_indices(64, 64)), "Triangular storage changed")
        row_sum = torch.zeros(64)
        row_sum.scatter_add_(0, rows, tensors[prefix + "linear"].abs().sum(0))
        row_sum += tensors[prefix + "bias"].abs()
        product_max = 0.
        if prefix + "products" in tensors:
            row_sum += tensors[prefix + "mix"].abs().sum(-1)
            products = tensors[prefix + "products"].abs()
            totals = torch.zeros(*products.shape[:-1], 64)
            totals.scatter_add_(-1, rows.expand_as(products), products)
            product_max = float(totals.max())
        norms["cells"].append({"combined_row_l1_max": float(row_sum.max()), "product_row_l1_max": product_max})
    verify_norms(norms)
    count = sum(t.numel() for k, t in tensors.items() if not k.endswith((".row", ".col")))
    demand(count == manifest["parameter_counts"][str(config["input_dim"])][config["condition"]]["parameter_count"],
           "Checkpoint parameter count differs")
    demand(set(state["rng"]) == {"cpu", "mps"} and "bit_generator" in state["data_rng"], "Missing continuation RNGs")
    optimizer = state["optimizer"]
    demand(optimizer is not None, "Missing optimizer state")
    if expected["step"]:
        demand(bool(optimizer["state"]), "Trained checkpoint has no optimizer history")
        demand(all(int(v["step"]) == expected["step"] for v in optimizer["state"].values()), "Optimizer step differs")
    else:
        demand(not optimizer["state"], "Random reference has optimizer history")
    result = {"independent_final_parameter_norms": norms, "parameter_count": count,
              "optimizer_step_verified": expected["step"], "training_seconds": state["training_seconds"],
              "full_only_parent": state.get("full_only_parent"),
              "import_verification": verify_import(path, state, manifest)}
    del state, tensors, optimizer
    gc.collect()
    return result


def inspect_logs(folder, condition, budget):
    paths = [folder / "training.jsonl"]
    if condition == "full_compute":
        paths.insert(0, folder.parent.parent / "full" / folder.name / "training.jsonl")
    entries = {}
    duplicates = 0
    for path in paths:
        demand(path.exists(), "Completed run is missing its training log")
        for line in path.read_text().splitlines():
            item = json.loads(line)
            step = item["step"]
            demand(isinstance(step, int) and 0 < step <= budget, "Invalid logged step")
            if step in entries:
                duplicates += 1
            entries[step] = item
    if condition == "random":
        demand(not entries, "Random reference has training rows")
        return {"rows": 0, "diagnostics": 0, "random_reference": True}
    demand(set(entries) == set(range(250, budget + 1, 250)) | {budget},
           "Training log lacks scheduled steps or final budget")
    diagnostics = []
    for step, item in sorted(entries.items()):
        losses = item["prefix_losses"]
        full = condition in ("full", "full_compute")
        demand(set(losses) == ({"64"} if full else {"8", "16", "32", "64"}), "Wrong logged loss widths")
        close(item["loss"], float(np.mean(list(losses.values()))), "Training loss aggregation", atol=2e-6, rtol=2e-6)
        demand(np.isfinite(item["training_seconds"]) and item["training_seconds"] >= 0, "Invalid training time")
        if step % 2500:
            continue
        diag = item["diagnostics"]
        demand(diag["step"] == step, "Diagnostic step differs")
        verify_norms(diag["norms"])
        demand(np.isfinite(diag["port_abs_max"]) and diag["port_abs_max"] <= 1 + 2e-6, "Port bound violated")
        demand(set(diag["prefix_errors"]) == {"8", "16", "32"}
               and all(0 <= v <= 1e-6 for v in diag["prefix_errors"].values()), "Prefix identity violated")
        for key in ("reader_gradient_norm", "cell_gradient_norm", "root_variance",
                    "root_effective_rank", "reader_tanh_saturation_fraction"):
            demand(np.isfinite(diag[key]) and diag[key] >= 0, "Invalid diagnostic: " + key)
        if condition != "direct":
            demand([d["heap_start"] for d in diag["by_depth"]] == [8, 4, 2, 1], "Missing depth diagnostics")
            demand(len(diag["port_gradient_norm_by_depth"]) == 4, "Missing port gradients")
            demand(all(np.isfinite(v) and v >= 0 for v in diag["port_gradient_norm_by_depth"]), "Invalid port gradient")
            for depth in diag["by_depth"]:
                demand(all(np.isfinite(v) and v >= 0 for v in depth.values()), "Invalid cell-depth value")
                demand(depth["affinity_error"] <= 1e-6, "Separate affinity violated")
                if condition in ("additive", "one_child"):
                    demand(depth["product_rms"] == 0, "Product-free control has product response")
                if condition == "one_child":
                    demand(depth["right_zero_change_rms"] == 0, "One-child control uses right input")
        projection = item["projection"]
        demand(np.isfinite(projection["head_projection_l2"]) and projection["head_projection_l2"] >= 0,
               "Invalid head projection")
        demand(all(np.isfinite(v) and v >= 0 for v in projection["cell_projection_l2"]), "Invalid cell projection")
        diagnostics.append(diag)
    descriptive = {key: [{"step": d["step"], "value": d[key]} for d in diagnostics]
                   for key in ("reader_gradient_norm", "cell_gradient_norm", "reader_tanh_saturation_fraction",
                               "root_variance", "root_effective_rank")}
    return {"rows": len(entries), "duplicate_rows_from_resumes": duplicates, "diagnostics": len(diagnostics),
            "descriptive_series": descriptive,
            "positive_reader_gradient_checkpoints": sum(d["reader_gradient_norm"] > 0 for d in diagnostics),
            "zero_reader_gradient_checkpoints": sum(d["reader_gradient_norm"] == 0 for d in diagnostics),
            "max_prefix_error": max(v for d in diagnostics for v in d["prefix_errors"].values()),
            "max_port_magnitude": max(d["port_abs_max"] for d in diagnostics),
            "full_compute_includes_parent_diagnostics": condition == "full_compute",
            "continuation_has_new_periodic_diagnostics": condition == "full_compute" and budget >= 52500}


def independent_comparison(nested, control):
    demand(len(nested) == len(control) == 5, "Comparison requires all five seeds")
    array = np.empty((5, 3, 8, 4, 256), dtype=float)
    for seed, pair in enumerate(zip(nested, control)):
        for s, stratum in enumerate(STRATA):
            for test, (name, kind) in enumerate((n, k) for n in CONSUMED for k in ("native", "built")):
                base = f"{stratum}/consumed_interaction/{kind}/{name}"
                for method, record in enumerate(pair):
                    for quantity, suffix in enumerate(("numerator", "denominator")):
                        array[seed, s, test, 2 * method + quantity] = record["primary"]["family_records"][base + "/" + suffix]["values"]
    sums = array.sum(-1)
    per_seed = (sums[..., 2] / sums[..., 3] - sums[..., 0] / sums[..., 1]).mean((1, 2))
    rng = np.random.default_rng(9341)
    distribution = np.empty(2000)
    for repeat in range(2000):
        seeds = rng.integers(0, 5, 5)
        changes = []
        for stratum in range(3):
            families = rng.integers(0, 256, 256)
            chosen = array[seeds, stratum][..., families].sum(-1)
            changes.append(float((chosen[..., 2] / chosen[..., 3] - chosen[..., 0] / chosen[..., 1]).mean()))
        distribution[repeat] = np.mean(changes)
    interval = np.quantile(distribution, [.025, .975])
    mean = float(per_seed.mean())
    return {"mean_control_minus_nested": mean, "paired95": interval.tolist(), "per_seed": per_seed.tolist(),
            "improvement_gate": bool(mean >= .05 and interval[0] > 0),
            "nested_composition_passes": sum(r["primary"]["composition_pass"] for r in nested),
            "control_composition_passes": sum(r["primary"]["composition_pass"] for r in control)}


def verify_manifest(out):
    manifest = read_json(out / "manifest.json")
    demand(np.__version__ == manifest["numpy"], "Use the frozen isolated NumPy runtime")
    manifest_hash = digest(out / "manifest.json")
    demand((out / "manifest.sha256").read_text().strip() == manifest_hash, "Manifest digest changed")
    demand(manifest["proposal_sha256"] == PROPOSAL, "Unreviewed proposal")
    admission = read_json(out / "audit_acceptance.json")
    demand(admission["accepted"] and admission["status"] == "accepted"
           and admission["manifest_sha256"] == manifest_hash
           and admission["code_hashes"] == manifest["code_hashes"], "No exact-manifest admission")
    for name, expected in manifest["code_hashes"].items():
        demand(digest(out / "sources" / name) == expected, "Frozen source changed: " + name)
        demand(digest(Path(__file__).parent / name) == expected, "Live scientific source changed: " + name)
    demand(digest(out / "sources" / "MATRYOSHKA_COMPOSITION_PROPOSAL.md") == PROPOSAL, "Proposal snapshot changed")
    demand(manifest["seeds"] == [0, 1, 2, 3, 4] and manifest["training"]["steps"] == 50000, "Frozen budget differs")
    return manifest, manifest_hash


def inspect_campaign(out, inventory_only=False):
    out = Path(out).resolve()
    manifest, manifest_hash = verify_manifest(out)
    rows, issues, evaluations = [], [], {}
    for family in manifest["families"]:
        if not inventory_only:
            for filename, key in (("observations.npy", "observation_sha256"), ("statistics.npz", "statistics_sha256")):
                demand(digest(out / "data" / family / filename) == manifest["data"][family][key], "Frozen data changed")
        for condition in manifest["conditions"]:
            for seed in manifest["seeds"]:
                folder = out / "runs" / family / condition / f"seed_{seed}"
                budget = (0 if condition == "random" else manifest["data"][family]["full_compute_steps"]
                          if condition == "full_compute" else 50000)
                run_id = {"manifest_sha256": manifest_hash, "family": family, "condition": condition,
                          "seed": seed, "step": budget}
                row = {"family": family, "condition": condition, "seed": seed, "budget": budget,
                       "state": "pending", "partial_checkpoint_present": (folder / "last.pt").exists()}
                rows.append(row)
                if not (folder / "final.pt").exists() or not (folder / "training_complete.json").exists():
                    continue
                try:
                    completion = read_json(folder / "training_complete.json")
                    identity(completion, run_id | {"budget": budget})
                    final_hash = digest(folder / "final.pt")
                    demand(completion["final_sha256"] == final_hash, "Final checkpoint digest differs")
                    row.update(state="trained_evaluation_pending", checkpoint_sha256=final_hash,
                               training_completion_record_valid=True)
                    if not inventory_only:
                        row["checkpoint"] = checkpoint_state(folder / "final.pt", run_id | {"budget": budget}, manifest)
                        close(completion["training_seconds"], row["checkpoint"]["training_seconds"], "Training seconds")
                        row["training_log"] = inspect_logs(folder, condition, budget)
                        if condition == "full_compute":
                            parent = folder.parent.parent / "full" / folder.name / "final.pt"
                            provenance = row["checkpoint"]["full_only_parent"]
                            demand(provenance is not None and Path(provenance["path"]).resolve() == parent.resolve()
                                   and provenance["sha256"] == digest(parent), "Full-compute provenance differs")
                        row["training_checkpoint_verified"] = True
                    if not (folder / "evaluation.json").exists():
                        continue
                    record = read_json(folder / "evaluation.json")
                    identity(record, run_id | {"checkpoint_sha256": final_hash})
                    demand(record["evaluation_spec"] == manifest["evaluation_spec"], "Evaluation protocol differs")
                    if inventory_only:
                        row["state"] = "artifacts_present_not_independently_verified"
                    else:
                        row["evaluation"] = verify_evaluation(record, manifest, run_id, final_hash)
                        row["state"] = "verified_complete"
                        evaluations[(family, condition, seed)] = record
                except (ValueError, KeyError, TypeError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
                    row.update(state="invalid", error=str(exc))
                    issues.append({"run": [family, condition, seed], "error": str(exc)})
    comparisons = {}
    profile_verified = False
    if not inventory_only and (out / "profile.json").exists():
        try:
            profile = read_json(out / "profile.json")
            demand(profile["manifest_sha256"] == manifest_hash, "Timing profile manifest differs")
            demand(set(profile["families"]) == set(manifest["families"]), "Timing profile lacks a world")
            for timings in profile["families"].values():
                demand(set(timings) == {"nested", "full"}, "Timing profile objectives differ")
                for timing in timings.values():
                    values = timing["seconds_per_step"]
                    demand(len(values) == 3 and all(np.isfinite(v) and v > 0 for v in values),
                           "Timing profile lacks three finite measurements")
                    close(timing["median_seconds"], float(np.median(values)), "Timing median")
            profile_verified = True
        except (ValueError, KeyError, TypeError) as exc:
            issues.append({"profile": str(exc)})
    if not inventory_only:
        for family in manifest["families"]:
            for control in ("full", "full_compute"):
                keys = [(family, method, seed) for method in ("nested", control) for seed in manifest["seeds"]]
                if all(key in evaluations for key in keys):
                    comparisons[family + "/" + control] = independent_comparison(
                        [evaluations[(family, "nested", s)] for s in manifest["seeds"]],
                        [evaluations[(family, control, s)] for s in manifest["seeds"]])
    complete = bool(not inventory_only and len(evaluations) == len(rows) and not issues and profile_verified)
    summary = {"manifest_sha256": manifest_hash, "verifier_sha256": digest(__file__),
               "inventory_only": inventory_only, "gpu_used": False, "models_instantiated": False,
               "expected_runs": len(rows), "verified_runs": len(evaluations),
               "training_completion_records_valid": sum(r.get("training_completion_record_valid", False) for r in rows),
               "training_checkpoints_verified": sum(r.get("training_checkpoint_verified", False) for r in rows),
               "partial_checkpoints_present": sum(r["partial_checkpoint_present"] for r in rows),
               "timing_profile_verified": profile_verified,
               "evidence_complete": complete, "complete": complete,
               "issues": issues, "runs": rows, "paired_comparisons": comparisons,
               "composition_claim_scope": "At least four of five verified seed passes per claimed family; improvement alone does not establish composition."}
    if not inventory_only and (out / "summary.json").exists():
        report = read_json(out / "summary.json")
        try:
            demand(report["expected_runs"] == len(rows), "Report schedule differs")
            demand(not report["complete"] or complete, "Report prematurely claims completion")
            demand(report["evaluated"] == len(evaluations), "Report total evaluated count differs")
            demand(set(report["paired_comparisons"]) == set(comparisons), "Report paired-comparison inventory differs")
            demand(len(report["rows"]) == len(manifest["families"]) * len(manifest["conditions"]),
                   "Report table is incomplete")
            for key, exact in comparisons.items():
                saved = report["paired_comparisons"][key]
                for field, value in exact.items():
                    if isinstance(value, list):
                        demand(len(saved[field]) == len(value), "Comparison length differs")
                        for a, b in zip(saved[field], value):
                            close(a, b, key + "/" + field)
                    elif isinstance(value, (bool, int)):
                        demand(saved[field] == value, "Comparison gate/count differs")
                    else:
                        close(saved[field], value, key + "/" + field)
            for published in report["rows"]:
                selected = [r for r in rows if r["family"] == published["family"]
                            and r["condition"] == published["condition"] and r["state"] == "verified_complete"]
                demand(published["evaluated"] == len(selected), "Report evaluated count differs")
                demand(published["composition_passes"] == sum(r["evaluation"]["composition_pass"] for r in selected),
                       "Report composition-pass count differs")
            summary["published_report_verified"] = True
        except (ValueError, KeyError, TypeError) as exc:
            issues.append({"report": str(exc)})
            summary.update(published_report_verified=False, complete=False)
    else:
        summary["published_report_verified"] = False
        summary["complete"] = False
    return summary


def human_report(result):
    status = "verified complete" if result["complete"] else "invalid evidence" if result["issues"] else "incomplete"
    lines = ["# Independent postrun verification", "",
             f"Status: **{status}**. Independently verified evaluations: {result['verified_runs']}/{result['expected_runs']}.",
             f"Budget-complete training records with matching file digests: {result.get('training_completion_records_valid', 0)}. "
             f"Checkpoint payloads and training logs independently verified: {result.get('training_checkpoints_verified', 0)}. "
             f"Partial checkpoints present: {result.get('partial_checkpoints_present', 0)}.", "",
             "This verifier reads saved artifacts only. It does not construct or run an encoder, fit probes, update weights, "
             "or use the GPU. A successful audit establishes that the published results match the frozen evidence; "
             "it does not by itself establish learned compositionality.", "",
             f"Manifest SHA256: {chr(96)}{result.get('manifest_sha256', 'unavailable')}{chr(96)}.",
             f"Verifier SHA256: {chr(96)}{result.get('verifier_sha256', 'unavailable')}{chr(96)}.", "",
             "| Family | Condition | Verified runs | Composition passes | Final logged saturation, median | Final logged effective rank, median |",
             "|---|---|---:|---:|---:|---:|"]
    groups = sorted({(r["family"], r["condition"]) for r in result["runs"]})
    for family, condition in groups:
        rows = [r for r in result["runs"] if (r["family"], r["condition"]) == (family, condition)]
        valid = [r for r in rows if r["state"] == "verified_complete"]
        def final_median(key):
            values = [r["training_log"]["descriptive_series"][key][-1]["value"]
                      for r in rows if r.get("training_log", {}).get("descriptive_series")]
            return "N/A" if not values else f"{np.median(values):.5g}"
        passes = "N/A" if condition == "direct" else str(sum(r["evaluation"]["composition_pass"] for r in valid))
        lines.append(f"| {family} | {condition} | {len(valid)}/{len(rows)} | {passes} | "
                     f"{final_median('reader_tanh_saturation_fraction')} | {final_median('root_effective_rank')} |")
    lines += ["", "Saturation, effective rank, variance and gradient activity are descriptive diagnostics with no new success thresholds. "
              "The JSON retains their time series and counts positive/zero encoder gradients. Structural constraints and the "
              "original 408 composition gates are checked separately. Full-compute continuations inherit the parent's periodic "
              "diagnostics; their short extra training interval may have no new 2,500-step diagnostic. Their final parameter bounds "
              "and optimizer budget are checked directly from the final checkpoint.", "",
              "## Independently recomputed comparisons", ""]
    if not result["paired_comparisons"]:
        lines.append("No comparison has five independently verified paired seeds yet.")
    for key, record in result["paired_comparisons"].items():
        lo, hi = record["paired95"]
        lines.append(f"- {key}: control-minus-Matryoshka error {record['mean_control_minus_nested']:.6g}, "
                     f"paired 95% interval [{lo:.6g}, {hi:.6g}], existing improvement criterion "
                     f"{'met' if record['improvement_gate'] else 'not met'}; Matryoshka composition passes "
                     f"{record['nested_composition_passes']}/5.")
    lines += ["", "A family-level composition claim requires at least four of five verified seed passes. "
              "A comparison advantage without those passes does not establish composition.", "",
              "## Evidence status", ""]
    for issue in result["issues"]:
        lines.append("- " + json.dumps(issue))
    if not result["issues"]:
        lines.append("No inconsistency found in the evidence checked.")
    if not result["complete"]:
        lines.append("The campaign is not certified complete. Pending, partial, unevaluated, invalid or inventory-only records are not completed scientific evidence.")
    lines.append(f"Published report verified: {result.get('published_report_verified', False)}.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Frozen campaign directory, read only")
    parser.add_argument("--output", type=Path, required=True, help="Separate verifier JSON output")
    parser.add_argument("--inventory-only", action="store_true", help="Never certifies completion")
    parser.add_argument("--require-complete", action="store_true", help="Compatibility flag; completeness is always required for exit code zero")
    args = parser.parse_args()
    demand(not args.output.resolve().is_relative_to(args.out.resolve()), "Verification output must be outside the read-only campaign directory")
    demand(args.output.suffix == ".json", "Use a .json output path; the sibling .md audit is also written")
    start = time.time()
    try:
        result = inspect_campaign(args.out, args.inventory_only)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        result = {"complete": False, "expected_runs": None, "verified_runs": 0,
                  "inventory_only": args.inventory_only, "runs": [], "paired_comparisons": {},
                  "issues": [{"campaign": str(exc)}], "gpu_used": False, "models_instantiated": False,
                  "verifier_sha256": digest(__file__), "published_report_verified": False}
    result["elapsed_seconds"] = time.time() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    args.output.with_suffix(".md").write_text(human_report(result))
    print(json.dumps({k: result[k] for k in ("complete", "expected_runs", "verified_runs", "inventory_only", "elapsed_seconds")}))
    if result["issues"]:
        return 1
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
