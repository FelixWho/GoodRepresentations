"""Grade frozen reuse results by private program categories, after completion.

Program formulas and primitive names are read here only to describe results;
they never select routes or update the frozen encoder/library.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(records):
    names = sorted({name for row in records for name, value in row.items()
                    if isinstance(value, dict) and "normalized_mse" in value})
    return {name: {metric: float(np.mean([row[name][metric] for row in records if name in row]))
                   for metric in ("mse", "normalized_mse", "r2")}
            for name in names}


def primitive_names(library):
    """Post-hoc naming; explicit thresholds may leave a mechanism unnamed."""
    names = {}
    for index, coefficient in enumerate(library["coefficients"]):
        _, a, b, interaction = coefficient
        if abs(interaction) > .9:
            names[index] = "product_like"
        elif abs(interaction) < .1 and min(abs(a), abs(b)) > .6:
            names[index] = "sum_like"
        else:
            names[index] = f"unnamed_module_{index}"
    return names


def grade(path):
    manifest_path = path/"frozen_reuse_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete":
        raise RuntimeError("Wait for every frozen reuse job before aggregate grading")
    contract = manifest["contract"]
    programs_path = path/"grading_only_programs.json"
    programs = json.loads(programs_path.read_text())
    perception_grading_path = path/"perception_grading.json"
    perception = json.loads(perception_grading_path.read_text())
    # The assignment was fitted on private TRAINING factors by the separate
    # perception grader. It is used here to describe a selected route only.
    training_assignments = {
        (entry["seed"], basis): {match["coordinate"]: match for match in values["train_fit_signed_permutation_affine"]
                               if match["coordinate"] is not None}
        for entry in perception["seeds"] for basis, values in entry["bases"].items()}
    for filename, expected in contract["input_sha256"].items():
        if sha(path/filename) != expected:
            raise RuntimeError(f"Frozen input hash mismatch: {filename}")
    for filename, expected in contract["source_sha256"].items():
        if sha(path/contract["source_snapshot"]/filename) != expected:
            raise RuntimeError(f"Frozen source snapshot hash mismatch: {filename}")
    grouped, overall, split_pairs = defaultdict(list), defaultdict(list), {}
    annotated, result_hashes, library_naming = [], {}, []
    audit = []
    for seed in contract["seeds"]:
        for basis in contract["bases"]:
            filename = f"reuse_seed{seed}_{basis}.json"
            result_hashes[filename] = sha(path/filename)
            result = json.loads((path/filename).read_text())
            freeze = result["audit"]
            if (freeze["target_query_labels_used_for_selection"] or freeze["encoder_updated"]
                    or freeze["target_library_sha256_before"] != freeze["target_library_sha256_after"]):
                raise RuntimeError("Frozen support-only inference audit failed")
            if result["perception_checkpoint_sha256"] != sha(path/f"perception_seed{seed}.pt"):
                raise RuntimeError("Perception checkpoint changed")
            if result["code_sha256"] != sha(path/f"codes_seed{seed}.npz"):
                raise RuntimeError("Frozen code archive changed")
            checkpoint = result["functional_library_checkpoint"]
            if checkpoint["sha256"] != sha(path/checkpoint["filename"]):
                raise RuntimeError("Functional library checkpoint changed")
            result_hashes[checkpoint["filename"]] = checkpoint["sha256"]
            names = primitive_names(result["library"])
            library_naming.append(dict(seed=seed, basis=basis, grading_only_names=names,
                                       effective_coefficients=result["library"]["coefficients"]))
            for support_size, summary in result["test"].items():
                for row in summary["tasks"]:
                    index = int(row["task"].rsplit("_", 1)[1])
                    kind, coordinates = programs["target"][index]
                    if set(row["support_indices"]) & set(row["query_indices"]):
                        raise RuntimeError("Target support/query rows overlap")
                    key = (seed, support_size, row["task"], row["repeat"])
                    split = (row["support_indices"], row["query_indices"])
                    if key in split_pairs and split_pairs[key] != split:
                        raise RuntimeError("DSReg/unrotated target split mismatch")
                    split_pairs[key] = split
                    annotated_row = dict(row, seed=seed, basis=basis,
                                         grading_only_kind=kind, grading_only_coordinates=coordinates,
                                         novelty="new_operator_composition" if kind in ("sum_sum", "product_product") else "new_argument_binding")
                    for index, name in names.items():
                        annotated_row[f"remove_{name}"] = row[f"remove_module_{index}"]
                    selected = row["program"]
                    annotated_row["selected_operator_names_grading_only"] = dict(
                        inner=names[selected["inner"]] if selected["calls"] == 2 else None,
                        outer=names[selected["outer"]] if selected["calls"] else None)
                    read_count = selected["calls"]+1
                    read_coordinates = [] if selected["literal"] is not None else selected["coordinates"][:read_count]
                    assignment = training_assignments[(seed, basis)]
                    physical_factors = [assignment.get(coordinate, {}).get("factor") for coordinate in read_coordinates]
                    correct_factors = (None not in physical_factors and set(physical_factors) == set(coordinates))
                    same_op = selected["calls"] == 2 and selected["inner"] == selected["outer"]
                    product_repeat = (same_op and names[selected["inner"]] == "product_like")
                    annotated_row["route_semantics_grading_only"] = dict(
                        physical_factors_from_training_assignment=physical_factors,
                        correct_physical_factor_set=correct_factors,
                        same_operator_twice=same_op,
                        same_product_like_operator_twice=product_repeat,
                        novel_product_route_and_factor_set_correct=kind == "product_product" and product_repeat and correct_factors)
                    if kind == "product_product" and product_repeat and correct_factors:
                        sign = selected["root_sign"]*np.prod([
                            selected["leaf_signs"][j]*np.sign(assignment[coordinate]["slope"])
                            for j, coordinate in enumerate(read_coordinates)])
                        annotated_row["route_semantics_grading_only"]["positive_physical_cubic_leading_sign"] = bool(sign > 0)
                    grouped[(basis, support_size, kind)].append(annotated_row)
                    overall[(basis, support_size)].append(annotated_row)
                    annotated.append(annotated_row)
            audit.append(dict(seed=seed, basis=basis, frozen_library=True,
                              frozen_perception=True, target_query_selection=False,
                              checkpoint_sha256=checkpoint["sha256"],
                              source_updates=result["config"]["steps"], source_restarts=result["config"]["restarts"],
                              scratch_updates=result["config"]["scratch_steps"], scratch_restarts=result["config"]["scratch_restarts"]))
    category_summary, overall_summary = {}, {}
    for (basis, support, kind), rows in grouped.items():
        category_summary.setdefault(basis, {}).setdefault(support, {})[kind] = dict(
            records=len(rows), metrics=summarize(rows),
            selected_two_calls_fraction=float(np.mean([row["program"]["calls"] == 2 for row in rows])),
            correct_physical_factor_set_fraction=float(np.mean([
                row["route_semantics_grading_only"]["correct_physical_factor_set"] for row in rows])),
            same_operator_twice_fraction=float(np.mean([
                row["route_semantics_grading_only"]["same_operator_twice"] for row in rows])),
            same_product_like_operator_twice_fraction=float(np.mean([
                row["route_semantics_grading_only"]["same_product_like_operator_twice"] for row in rows])),
            minimum_reuse_r2=float(min(row["reuse"]["r2"] for row in rows)))
    for (basis, support), rows in overall.items():
        per_seed = {str(seed): summarize([row for row in rows if row["seed"] == seed])
                    for seed in contract["seeds"]}
        overall_summary.setdefault(basis, {})[support] = dict(
            records=len(rows), metrics=summarize(rows), per_seed=per_seed,
            seed_standard_deviation_reuse_r2=float(np.std(
                [entry["reuse"]["r2"] for entry in per_seed.values()], ddof=1)))
    product_criteria = {}
    for support in ("32", "128"):
        rows = grouped[("dsreg", support, "product_product")]
        measured = summarize(rows)["reuse"]["normalized_mse"]
        product_criteria[support] = dict(
            required_normalized_mse_at_most=.05, measured_mean_normalized_mse=measured,
            passed=measured <= .05,
            individual_tasks_passed=sum(row["reuse"]["normalized_mse"] <= .05 for row in rows),
            individual_tasks=len(rows),
            repeated_product_and_factor_set_correct_fraction=float(np.mean([
                row["route_semantics_grading_only"]["novel_product_route_and_factor_set_correct"] for row in rows])))
    return dict(
        purpose="Post-training descriptive grading only; no primitive names, programs, factor bindings, or query outcomes feed routing or learning",
        semantic_categories=programs["target"],
        category_scope="Repeated sum/product are new operator compositions; held-out mixed targets are new argument bindings. All image/state factor combinations are sampled from the same full-support Gaussian law.",
        linear_task_caveat="Repeated normalized sum is linear, so a support-fit dense linear baseline can solve it. Repeated product is the key novel nonlinear three-input composition.",
        primitive_naming="After freezing, |c3|>.9 names product-like, and |c3|<.1 with |c1|,|c2|>.6 names sum-like. Signed input/root routing handles signs. Names never affect training or support-selected programs.",
        novel_product_accuracy_criteria=product_criteria,
        novel_product_accuracy_passed_all_support_sizes=all(row["passed"] for row in product_criteria.values()),
        semantic_reuse_audit="A two-call trace alone does not establish useful reuse. Evidence consists of independent outcome prediction on a new nonlinear three-input function, support-only route selection with frozen learned coefficients, repeated use of the learned product-like body on the train-matched physical factor set, and degradation after one-call restriction or product-module removal with full rerouting. The strict normalized-MSE criterion remains failed even when these structural checks pass.",
        all_target_splits_paired=True, frozen_inference_audits=audit,
        library_naming=library_naming, overall=overall_summary,
        by_private_program_category=category_summary, annotated_target_records=annotated,
        provenance=dict(manifest_sha256=sha(manifest_path), private_programs_sha256=sha(programs_path),
                        perception_grading_sha256=sha(perception_grading_path),
                        grader_sha256=sha(__file__), result_and_library_sha256=result_hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = grade(args.output)
    (args.output/"reuse_grading.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({basis: {support: value["metrics"]["reuse"] for support, value in entries.items()}
                      for basis, entries in report["overall"].items()}, indent=2))


if __name__ == "__main__":
    main()
