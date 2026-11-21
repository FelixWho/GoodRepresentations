"""Separate post-hoc oracle-factor diagnostic audit; no learner mutation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grade(path):
    manifest = json.loads((path/"frozen_reuse_manifest.json").read_text())
    programs = json.loads((path/"grading_only_programs.json").read_text())["target"]
    comparable = ("steps", "restarts", "learning_rate", "train_support_size", "train_query_size",
                  "route_interval", "validate_every", "warmup_fraction", "soft_topk",
                  "temperature_start", "temperature_end", "signed_programs", "coefficient_bound",
                  "input_bound", "intermediate_bound", "gradient_clip", "support_sizes",
                  "query_size", "evaluation_repeats", "num_threads")
    rows, audit, hashes = [], [], {}
    for seed in manifest["contract"]["seeds"]:
        oracle_path = path/f"oracle_factor_reuse_seed{seed}.json"
        main_path = path/f"reuse_seed{seed}_dsreg.json"
        oracle, main = [json.loads(file.read_text()) for file in (oracle_path, main_path)]
        hashes[oracle_path.name] = sha(oracle_path)
        hashes[main_path.name] = sha(main_path)
        differences = {key: [oracle["config"][key], main["config"][key]]
                       for key in comparable if oracle["config"][key] != main["config"][key]}
        paired = True
        for support, summary in oracle["test"].items():
            for row, primary in zip(summary["tasks"], main["test"][support]["tasks"]):
                paired &= all(row[key] == primary[key]
                              for key in ("task", "repeat", "support_indices", "query_indices"))
                kind = programs[int(row["task"].rsplit("_", 1)[1])][0]
                rows.append(dict(seed=seed, support=support, category=kind,
                                 oracle=row["reuse"], image_method=primary["reuse"]))
        frozen = oracle["audit"]["target_library_sha256_before"] == oracle["audit"]["target_library_sha256_after"]
        isolated = oracle["factors_supplied"] and not oracle["image_encoder_used"]
        same_class = oracle["hypothesis_class"] == main["hypothesis_class"]
        same_tasks = oracle["fit"]["source_task_count"] == main["fit"]["source_task_count"] == 6
        diagnostic_source_unchanged = oracle["source_sha256"] == sha(Path(__file__).parent/"diagnose_image_mvp_oracle.py")
        if differences or not (paired and frozen and isolated and same_class and same_tasks and diagnostic_source_unchanged):
            raise RuntimeError("Oracle diagnostic fairness audit failed")
        audit.append(dict(seed=seed, optimizer_and_episodic_config_differences=differences,
                          identical_target_splits=paired, same_program_grammar=same_class,
                          same_six_source_tasks=same_tasks, frozen_library=frozen,
                          isolated_true_factors=isolated,
                          diagnostic_source_unchanged=diagnostic_source_unchanged, role=oracle["role"]))
    main_unchanged = all(sha(path/job["result"]) == job["result_sha256"]
                         for job in manifest["completed_jobs"])
    engine_path = Path(__file__).parent/"image_reuse_engine.py"
    engine_unchanged = sha(engine_path) == manifest["contract"]["source_sha256"]["image_reuse_engine.py"]
    if not (main_unchanged and engine_unchanged):
        raise RuntimeError("Primary source/results changed after frozen main run")
    summary = {}
    for support in ("32", "128"):
        summary[support] = {}
        for category in ("all", "sum_sum", "product_product", "sum_product", "product_sum"):
            subset = [row for row in rows if row["support"] == support and
                      (category == "all" or row["category"] == category)]
            summary[support][category] = dict(
                records=len(subset),
                oracle={metric: float(np.mean([row["oracle"][metric] for row in subset]))
                        for metric in ("mse", "normalized_mse", "r2")},
                image_method={metric: float(np.mean([row["image_method"][metric] for row in subset]))
                              for metric in ("mse", "normalized_mse", "r2")})
    per_seed = {}
    for seed in manifest["contract"]["seeds"]:
        per_seed[str(seed)] = {}
        for support in ("32", "128"):
            per_seed[str(seed)][support] = {}
            for category in ("all", "product_product"):
                subset = [row for row in rows if row["seed"] == seed and row["support"] == support
                          and (category == "all" or row["category"] == category)]
                per_seed[str(seed)][support][category] = {
                    method: {metric: float(np.mean([row[method][metric] for row in subset]))
                             for metric in ("mse", "normalized_mse", "r2")}
                    for method in ("oracle", "image_method")}
    return dict(
        role="Oracle-factor diagnostic ONLY; never counted as image-method success",
        source_interface_audit="The separate diagnostic reads private factor values as x and the exact same public scalar outcomes as y, retaining opaque task IDs. It supplies no operator identities, program formulas, or target-query-selected routes.",
        fairness_audit=audit, primary_result_hashes_unchanged=main_unchanged,
        primary_engine_hash_unchanged=engine_unchanged,
        allowed_config_differences="Oracle disables scratch/shuffled controls. They run after main library fitting and evaluation and do not affect compared oracle/main predictions. Source training and target routing budgets are matched.",
        interpretation="The near-zero oracle error demonstrates that this constrained engine and budget can solve the task family with accurate factor inputs. The image-method gap implicates its learned representation/interface and the downstream fitting interaction; the control does not establish that every error is caused solely by encoder noise. It is not a formal upper bound.",
        summary=summary, per_seed=per_seed, records=rows,
        provenance=dict(result_sha256=hashes,
                        private_factor_file_sha256=sha(path/"grading_only.npz"),
                        public_outcomes_sha256=sha(path/"observations.npz"),
                        private_programs_sha256=sha(path/"grading_only_programs.json"),
                        primary_manifest_sha256=sha(path/"frozen_reuse_manifest.json"),
                        diagnostic_source_sha256=sha(Path(__file__).parent/"diagnose_image_mvp_oracle.py"),
                        reuse_engine_sha256=sha(engine_path), grader_sha256=sha(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = grade(args.output)
    (args.output/"oracle_grading.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"]["128"], indent=2))


if __name__ == "__main__":
    main()
