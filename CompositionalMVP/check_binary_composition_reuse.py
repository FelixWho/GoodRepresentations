#!/usr/bin/env python3
"""Exact, finite test of frozen functional composition from opaque I/O tasks.

This is a functional-reuse toy, not a perception or latent-factor experiment.
Three separately observed bits are architectural input ports.  No latent variable
count, primitive identity, or task program is supplied to the learner.  The
learner enumerates all 136 nonempty Boolean-gate banks of size at most two
(singletons represented by duplicate entries), including constant/projection
gates.  It fits each training task by an unknown program with at most two calls.

Locality is substantive: one bit per port, no query-aware encoder, global head,
shared sample-dependent state, continuous task weights, or uncharged computation
in routing.  The optional learned-code audit uses one shared local unary encoder
and its inverse decoder when invertible.  This does not infer a physical ontology.

Held-out routing receives only support labels.  Its neutral prior is uniform over
distinct representable truth tables, not syntactic programs.  Every support-index
subset of each specified size is evaluated; query labels never break ties.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


ROWS = tuple(itertools.product((0, 1), repeat=3))
Table = tuple[int, ...]
Bank = tuple[int, ...]
RAW_COLUMNS = tuple(tuple(row[i] for row in ROWS) for i in range(3))
ALL_BANKS = tuple(itertools.combinations_with_replacement(range(16), 2))
IDENTITY = (0, 1)
UNARY_MAPS = tuple(itertools.product((0, 1), repeat=2))


def gate(g: int, a: int, b: int) -> int:
    """Bit 2*a+b of g is its Boolean truth-table entry."""
    return (g >> (2 * a + b)) & 1


def gate_table(g: int, a: Table, b: Table) -> Table:
    return tuple(gate(g, x, y) for x, y in zip(a, b))


def table_id(table: Table) -> str:
    return "".join(map(str, table))  # Rows ordered 000, 001, ..., 111.


def gate_name(g: int) -> str:
    return {0: "FALSE", 6: "XOR", 8: "AND", 9: "XNOR", 14: "OR", 15: "TRUE"}.get(g, f"gate_{g}")


@dataclass(frozen=True, order=True)
class Program:
    calls: int
    text: str


def functions(
    bank: Bank,
    max_calls: int = 2,
    encoder: tuple[int, int] = IDENTITY,
    decoder: tuple[int, int] = IDENTITY,
) -> dict[Table, Program]:
    """Deduplicate semantically, retaining the shortest admissible program.

    Both tree orientations and every observed-port routing are allowed,
    including repeated reads.  Thus all six distinct-port permutations occur.
    Zero-call input copies and literal constants are also allowed.
    """
    columns = tuple(tuple(encoder[x] for x in c) for c in RAW_COLUMNS)
    out: dict[Table, Program] = {}

    def add(encoded: Table, program: Program) -> None:
        decoded = tuple(decoder[x] for x in encoded)
        if decoded not in out or program < out[decoded]:
            out[decoded] = program

    for value in (0, 1):
        add((value,) * 8, Program(0, f"literal[{value}]"))
    for i, col in enumerate(columns):
        add(col, Program(0, f"input[{i}]"))
    if max_calls >= 1:
        for g in sorted(set(bank)):
            for i, j in itertools.product(range(3), repeat=2):
                add(gate_table(g, columns[i], columns[j]), Program(1, f"g{g}(input[{i}],input[{j}])"))
    if max_calls >= 2:
        for inner, outer in itertools.product(sorted(set(bank)), repeat=2):
            for i, j, k in itertools.product(range(3), repeat=3):
                a, b, c = columns[i], columns[j], columns[k]
                add(gate_table(outer, gate_table(inner, a, b), c), Program(2, f"g{outer}(g{inner}(input[{i}],input[{j}]),input[{k}])"))
                add(gate_table(outer, a, gate_table(inner, b, c)), Program(2, f"g{outer}(input[{i}],g{inner}(input[{j}],input[{k}]))"))
    return out


def errors(a: Table, b: Table, indices=range(8)) -> int:
    return sum(a[i] != b[i] for i in indices)


def min_errors(target: Table, hypotheses, indices=range(8)) -> int:
    return min(errors(target, h, indices) for h in hypotheses)


def select_banks(tasks: tuple[Table, ...], hypotheses: dict[Bank, dict[Table, Program]], indices=range(8)):
    # Independent task programs, one frozen shared bank; task formula is unknown.
    losses = {bank: sum(min_errors(t, fs, indices) for t in tasks) for bank, fs in hypotheses.items()}
    best = min(losses.values())
    return best, tuple(bank for bank, loss in losses.items() if loss == best)


def omitted_input_bayes_risk(target: Table, omitted: int) -> float:
    """Exact optimum over ALL functions of the remaining observed bits."""
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for x, y in zip(ROWS, target):
        groups[tuple(v for i, v in enumerate(x) if i != omitted)].append(y)
    return sum(min(sum(ys), len(ys) - sum(ys)) for ys in groups.values()) / 8


def route_stats(target: Table, hypotheses, support_size: int) -> dict:
    """Uniform support ERM over distinct functions; no query-based selection."""
    hypotheses = tuple(sorted(hypotheses))
    records = []
    for support in itertools.combinations(range(8), support_size):
        query = tuple(i for i in range(8) if i not in support)
        best = min_errors(target, hypotheses, support)
        tied = tuple(h for h in hypotheses if errors(target, h, support) == best)
        random_error = sum(Fraction(errors(target, h, query), len(query)) for h in tied) / len(tied)
        brier = Fraction(0)
        majority_error = Fraction(0)
        for i in query:
            prob = Fraction(sum(h[i] for h in tied), len(tied))
            brier += (prob - target[i]) ** 2 / len(query)
            majority_error += (Fraction(1, 2) if prob == Fraction(1, 2) else int((prob > Fraction(1, 2)) != target[i])) / len(query)
        records.append((len(tied), best, random_error, brier, majority_error))
    count = len(records)
    return {
        "support_size": support_size,
        "number_of_target_independent_splits": count,
        "unique_erm_function_fraction": sum(r[0] == 1 for r in records) / count,
        "mean_erm_function_count": sum(r[0] for r in records) / count,
        "mean_minimum_support_errors": sum(r[1] for r in records) / count,
        "mean_uniform_function_query_error": float(sum(r[2] for r in records) / count),
        "mean_posterior_predictive_brier": float(sum(r[3] for r in records) / count),
        "mean_majority_query_error_with_random_ties": float(sum(r[4] for r in records) / count),
        "worst_uniform_function_query_error": float(max(r[2] for r in records)),
        "erm_function_count_histogram": dict(sorted(Counter(r[0] for r in records).items())),
    }


def canonical_gate(g: int, encoder, decoder) -> int:
    return sum(decoder[gate(g, encoder[a], encoder[b])] << (2 * a + b) for a, b in itertools.product((0, 1), repeat=2))


def support_query_meta_score(tasks: tuple[Table, ...], hypotheses, support_size: int):
    """Actual bilevel objective, exact rational arithmetic and no query routing.

    The inner problem minimizes support errors over distinct functions.  Its
    uniform tie posterior gives query probabilities; the outer proper objective
    is their squared error.  Task and support-index subsets are both uniform.
    """
    brier = Fraction(0)
    random_function_error = Fraction(0)
    splits = 0
    for target in tasks:
        for support in itertools.combinations(range(8), support_size):
            query = tuple(i for i in range(8) if i not in support)
            best = min_errors(target, hypotheses, support)
            tied = tuple(h for h in hypotheses if errors(target, h, support) == best)
            for i in query:
                prob = Fraction(sum(h[i] for h in tied), len(tied))
                brier += (prob - target[i]) ** 2 / len(query)
            random_function_error += sum(Fraction(errors(target, h, query), len(query)) for h in tied) / len(tied)
            splits += 1
    return brier / splits, random_function_error / splits


def rank_meta_objective(tasks, hypotheses, fitted_bank: Bank, support_size: int) -> dict:
    scores = {
        bank: support_query_meta_score(tasks, fs, support_size)
        for bank, fs in hypotheses.items()
    }
    minimum = min(value[0] for value in scores.values())
    ranking = []
    for bank in sorted(scores, key=lambda b: (scores[b][0], b)):
        brier, random_error = scores[bank]
        ranking.append({
            "rank_with_ties": 1 + sum(v[0] < brier for v in scores.values()),
            "bank": bank,
            "mean_query_brier": float(brier),
            "mean_query_brier_exact": str(brier),
            "mean_uniform_function_query_error": float(random_error),
            "mean_uniform_function_query_error_exact": str(random_error),
        })
    fitted = next(entry for entry in ranking if entry["bank"] == fitted_bank)
    return {
        "support_size": support_size,
        "number_of_task_support_splits_per_bank": len(tasks) * len(tuple(itertools.combinations(range(8), support_size))),
        "objective": "Mean query Brier loss after support-only ERM and uniform posterior over distinct tied functions; average every support-index subset and both training tasks.",
        "minimum_mean_query_brier": float(minimum),
        "minimum_mean_query_brier_exact": str(minimum),
        "minimizing_banks": [bank for bank, value in scores.items() if value[0] == minimum],
        "full_table_fit_bank_comparison": fitted,
        "full_table_fit_bank_is_unique_meta_minimizer": sum(value[0] == minimum for value in scores.values()) == 1 and scores[fitted_bank][0] == minimum,
        "ranking_all_136_banks": ranking,
    }


def run() -> dict:
    # These functions construct the external IO fixture only.  The fitting and
    # routing routines receive tables; no gate or composition labels are passed.
    training = (
        tuple((x ^ y) & z for x, y, z in ROWS),
        tuple((x & y) ^ z for x, y, z in ROWS),
    )
    heldout = {
        "H0": tuple(x & y & z for x, y, z in ROWS),
        "H1": tuple(x ^ y ^ z for x, y, z in ROWS),
        "H2": tuple(x & (y ^ z) for x, y, z in ROWS),
    }
    hypotheses = {bank: functions(bank) for bank in ALL_BANKS}
    loss, fitted = select_banks(training, hypotheses)
    assert len(ALL_BANKS) == 136 and loss == 0 and fitted == ((6, 8),)
    bank = fitted[0]
    learned = hypotheses[bank]
    assert all(learned[t].calls == 2 for t in (*training, *heldout.values()))
    assert all(omitted_input_bayes_risk(t, i) > 0 for t in (*training, *heldout.values()) for i in range(3))
    assert all(learned[(value,) * 8].calls == 0 for value in (0, 1))
    assert all(learned[column].calls == 0 for column in RAW_COLUMNS)

    # A learned shared local code may be identity or complement.  Decoding is
    # its inverse, so those code conventions must be treated as equivalent.
    code_candidates = []
    constant_encoder_exact_fits = 0
    for encoder in UNARY_MAPS:
        decoders = (encoder,) if encoder[0] != encoder[1] else UNARY_MAPS
        for decoder in decoders:
            for candidate in ALL_BANKS:
                fs = functions(candidate, encoder=encoder, decoder=decoder)
                if all(t in fs for t in training):
                    if encoder[0] == encoder[1]:
                        constant_encoder_exact_fits += 1
                    code_candidates.append({
                        "local_encoder": encoder,
                        "inverse_decoder": decoder,
                        "bank": candidate,
                        "canonical_raw_bit_bank": sorted(canonical_gate(g, encoder, decoder) for g in set(candidate)),
                    })
    assert constant_encoder_exact_fits == 0
    assert len(code_candidates) == 2
    assert all(c["canonical_raw_bit_bank"] == [6, 8] for c in code_candidates)

    one_call = functions(bank, max_calls=1)
    # This baseline may choose ANY of the 16 binary Boolean functions and any
    # two input ports, but has no access to the third input or a global head.
    universal_one_call = functions(tuple(range(16)), max_calls=1)
    single_gate_banks = {b: fs for b, fs in hypotheses.items() if b[0] == b[1]}
    single_gate_loss, best_single_gate = select_banks(training, single_gate_banks)
    assert single_gate_loss > 0

    evaluation = {}
    for task_id, target in heldout.items():
        evaluation[task_id] = {
            "io_truth_table": table_id(target),
            "minimum_program_calls": learned[target].calls,
            "a_canonical_program_for_posthoc_audit_only": learned[target].text,
            "support_only_routing": {
                name: [route_stats(target, fs, k) for k in (3, 4, 6)]
                for name, fs in (("frozen_learned_library", learned), ("at_most_one_call_learned_library", one_call), ("any_binary_gate_one_call", universal_one_call))
            },
            "oracle_full_table_diagnostics_only": {
                "frozen_composition_error": min_errors(target, learned) / 8,
                "one_call_learned_library_error": min_errors(target, one_call) / 8,
                "any_binary_gate_one_call_error": min_errors(target, universal_one_call) / 8,
                "best_possible_error_omitting_each_input": [omitted_input_bayes_risk(target, i) for i in range(3)],
            },
        }

    full_training_diagnostics = []
    for target in training:
        full_training_diagnostics.append({
            "io_truth_table": table_id(target),
            "minimum_calls": learned[target].calls,
            "a_canonical_program_for_posthoc_audit_only": learned[target].text,
            "best_error_omitting_each_input": [omitted_input_bayes_risk(target, i) for i in range(3)],
            "best_error_after_removing_module_and_rerouting": {
                gate_name(removed): min_errors(target, functions(tuple(g for g in bank if g != removed))) / 8 for removed in bank
            },
        })

    failure_controls = {}
    for name, tasks, indices in (
        ("only_first_training_task", training[:1], tuple(range(8))),
        ("only_second_training_task", training[1:], tuple(range(8))),
        ("both_tasks_but_only_observation_000", training, (0,)),
    ):
        best, candidates = select_banks(tasks, hypotheses, indices)
        failure_controls[name] = {
            "minimum_training_errors": best,
            "number_of_tied_libraries": len(candidates),
            "libraries": candidates,
            "libraries_unable_to_express_all_heldout_tables": sum(any(t not in hypotheses[b] for t in heldout.values()) for b in candidates),
        }
        assert len(candidates) > 1

    return {
        "experiment": "exact_binary_frozen_composition_reuse",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Functional reuse across three separately observed input bits; not perception, latent-variable discovery, causal identification, or recovery of a physical ontology.",
        "architecture_and_data_assumptions": [
            "Three separate observed input positions, each locally encoded into one bit before task routing; no record encoder sees another record.",
            "The initial check fixes identity coding; the learned-code audit uses a shared local unary map and its inverse output decoder when invertible.",
            "Nonempty bank of at most two binary Boolean functions; all 16 truth tables, including constants/projections, are candidates. Duplicate bank entries represent a one-function bank.",
            "At most two primitive calls; both tree orientations and every observed-port routing, including repeated reads and all distinct-port permutations. Zero-call copies/constants and one-call programs are allowed. A repeated-leaf two-call program sees at most two distinct inputs and cannot fit the three-input-essential training targets.",
            "No query-aware encoder, arbitrary global output head, sample-dependent shared memory/randomness, continuous adaptation, or task identifier entering primitive values.",
            "Complete ordinary IO tables for two training tasks. No true programs or primitive names are given to fitting or support routing.",
            "At evaluation the encoder and primitive bank are frozen. Task support can select only an existing discrete bounded program.",
            "Primary held-out results average all support-index subsets at each size, fixed independently of target labels. Query labels are used only for evaluation.",
            "Programs are deduplicated by their complete representable function; the router uses a uniform prior over distinct functions, so dummy program multiplicity earns no advantage.",
            "The finite hypothesis class may be evaluated on every unlabeled input to deduplicate functions; this uses no target query labels.",
        ],
        "proper_objective": "Minimize sum of ordinary observed-label squared errors (equivalently errors for deterministic gates), selecting each training task's unknown program under one shared frozen bank. No usage-count or ablation-gap bonus.",
        "actual_support_query_meta_objective_ranking": {
            str(k): rank_meta_objective(training, hypotheses, bank, k) for k in (4, 6)
        },
        "enumeration": {
            "number_of_candidate_gate_banks": len(ALL_BANKS),
            "ordered_two_gate_equivalent_count": 256,
            "minimum_training_errors": loss,
            "minimizing_banks": fitted,
            "learned_bank_names_for_posthoc_audit": [gate_name(g) for g in bank],
            "number_of_distinct_learned_bank_functions": len(learned),
            "learned_local_code_exact_fit_candidates": code_candidates,
            "constant_encoder_exact_fits": constant_encoder_exact_fits,
        },
        "training_task_diagnostics": full_training_diagnostics,
        "heldout_task_formula_key_for_posthoc_audit_only": {"H0": "x AND y AND z", "H1": "x XOR y XOR z", "H2": "x AND (y XOR z)"},
        "heldout_evaluation": evaluation,
        "single_gate_reused_for_up_to_two_calls_control": {
            "minimum_errors_across_both_full_training_tables": single_gate_loss,
            "error_rate": single_gate_loss / 16,
            "best_single_gate_banks": best_single_gate,
        },
        "trivial_solution_audits": {
            "zero_call_constant_target_minimum_calls": [learned[(value,) * 8].calls for value in (0, 1)],
            "zero_call_input_copy_target_minimum_calls": [learned[column].calls for column in RAW_COLUMNS],
            "duplicate_entry_banks_fitting_both_training_tasks": sum(b[0] == b[1] for b in fitted),
            "banks_with_constant_gate_fitting_both_training_tasks": sum(any(g in (0, 15) for g in b) for b in fitted),
            "banks_with_projection_gate_fitting_both_training_tasks": sum(any(g in (10, 12) for g in b) for b in fitted),
            "all_training_and_selected_heldout_functions_need_two_calls_and_three_observed_inputs": True,
            "global_encoder_firewall_failure_control": {
                "construction": "An unrestricted global task-blind encoder can store the two training outputs as two code slots; each task then selects its answer slot with zero mechanism calls.",
                "training_errors_with_that_answer_bank": 0,
                "why_excluded_here": "Each encoder sees only one observed bit and emits one bit, with no access to another record. Every training target has strictly positive optimal error when any observed input is omitted.",
            },
        },
        "failure_controls": failure_controls,
        "limitations": [
            "The input partition, one-bit interface, arity, call limit and no-global-head rule are substantive architecture priors. They exclude joint answer banks and universal three-input heads by construction.",
            "Local encoding cannot fabricate a share of information from another observed input; local within-record reparameterizations are allowed. Arbitrary global encoders invalidate this protection.",
            "The shared encoder/decoder convention matters. This audit does not establish identifiability with arbitrary independently coded ports or unrestricted output decoding.",
            "Complete training truth tables and a tiny exhaustive hypothesis class make this an existence check, not a scalable learning algorithm or a general guarantee of compositional generalization.",
            "Ambiguous support subsets can leave several novel-task functions possible. Their nonzero query errors are retained rather than resolved with held-out labels.",
            "Full-table minimum errors and module/input deletion optima are diagnostics, never the support-only router or the training objective.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "binary_composition_reuse.json")
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "source_sha256": result["source_sha256"],
        "result_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "minimizing_banks": result["enumeration"]["minimizing_banks"],
        "learned_code_exact_fit_count": len(result["enumeration"]["learned_local_code_exact_fit_candidates"]),
        "heldout_frozen_library_mean_query_errors": {
            task: {str(s["support_size"]): s["mean_uniform_function_query_error"] for s in data["support_only_routing"]["frozen_learned_library"]}
            for task, data in result["heldout_evaluation"].items()
        },
        "actual_support_query_meta_objective": {
            k: {
                "minimum_query_brier": data["minimum_mean_query_brier"],
                "minimizing_banks": data["minimizing_banks"],
                "and_xor_rank": data["full_table_fit_bank_comparison"]["rank_with_ties"],
                "and_xor_brier": data["full_table_fit_bank_comparison"]["mean_query_brier"],
                "and_xor_unique_minimizer": data["full_table_fit_bank_is_unique_meta_minimizer"],
            } for k, data in result["actual_support_query_meta_objective_ranking"].items()
        },
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
