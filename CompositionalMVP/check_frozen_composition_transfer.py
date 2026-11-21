"""Exact toy checks of frozen computational reuse, including an ambiguity case.

Run with Python 3; only the standard library is required.  This is exhaustive
finite function/program search, not neural optimization or an experiment on the
existing representation learners.  The learner receives opaque task IDs and
input/output tables, never fixture decomposition or primitive labels.

Training tasks provide their ENTIRE input/output tables.  Only the new task has
one support example followed by disjoint query inputs.  Thus the positive result
checks new-task transfer with frozen computations, not few-shot module learning.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys


Table = tuple[int, ...]
Program = tuple[int, ...]
Library = tuple[Table, Table]
PROGRAMS: tuple[Program, ...] = ((0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1))


def execute(program: Program, library: Library) -> Table:
    """Tokens are executed left to right; no task ID or hidden state is passed."""
    output = tuple(range(len(library[0])))
    for module_id in program:
        module = library[module_id]
        output = tuple(module[value] for value in output)
    return output


def fit_libraries(
    training_tasks: dict[str, Table], *, enumerate_all_maps: bool
) -> tuple[list[Library], int]:
    """Search unknown modules AND task programs from opaque observed tables.

    No held-out support, query, generator, or decomposition enters this function.
    A library fits if some length-one/two program exactly matches every table.
    """
    q = len(next(iter(training_tasks.values())))
    maps = list(
        itertools.product(range(q), repeat=q)
        if enumerate_all_maps
        else itertools.permutations(range(q))
    )
    observed = set(training_tasks.values())
    fitting = []
    for first in maps:
        for second in maps:
            library = (first, second)
            functions = {execute(program, library) for program in PROGRAMS}
            if observed <= functions:
                fitting.append(library)
    return fitting, len(maps) ** 2


def select_from_support(
    library: Library, support: tuple[tuple[int, int], ...]
) -> tuple[list[Program], float]:
    """Program selection uses support only; ties are retained, never oracle-broken."""
    errors = {
        program: sum(execute(program, library)[x] != y for x, y in support)
        / len(support)
        for program in PROGRAMS
    }
    minimum = min(errors.values())
    return [program for program, error in errors.items() if error == minimum], minimum


def error_on(table: Table, target: Table, inputs: tuple[int, ...]) -> float:
    return sum(table[x] != target[x] for x in inputs) / len(inputs)


def audit_library(
    library: Library,
    training_tasks: dict[str, Table],
    support: tuple[tuple[int, int], ...],
    target: Table,
) -> dict:
    """Query truth is used here only after support-only selection has completed."""
    q = len(target)
    query_inputs = tuple(x for x in range(q) if x not in {x for x, _ in support})
    selected, support_error = select_from_support(library, support)
    functions = {program: execute(program, library) for program in PROGRAMS}
    training_programs = {
        task_id: [program for program, table in functions.items() if table == observed]
        for task_id, observed in training_tasks.items()
    }
    previously_used = {program for values in training_programs.values() for program in values}
    predictions = [functions[program] for program in selected]
    query_error = sum(error_on(table, target, query_inputs) for table in predictions) / len(predictions)
    task_uses = {
        str(module_id): [
            task_id for task_id, choices in training_programs.items()
            if any(module_id in program for program in choices)
        ]
        for module_id in range(2)
    }
    ablations = []
    for program in selected:
        if functions[program] != target:
            continue
        for position in range(len(program)):
            # Removing a call means substituting identity, with every other call frozen.
            shortened = program[:position] + program[position + 1:]
            ablations.append({
                "program_execution_order": program,
                "removed_call_position": position,
                "query_error": error_on(execute(shortened, library), target, query_inputs),
            })
    return {
        "modules": library,
        "module_sha256": hashlib.sha256(json.dumps(library).encode()).hexdigest(),
        "inferred_training_programs_execution_order": training_programs,
        "training_task_uses_per_module": task_uses,
        "new_task_support_minimum_error": support_error,
        "support_selected_programs_execution_order": selected,
        "selected_programs_all_unseen_in_training": all(p not in previously_used for p in selected),
        "selected_predictions": predictions,
        "new_task_query_error_uniform_over_support_ties": query_error,
        "target_realizable_by_library": target in functions.values(),
        "removed_call_ablations": ablations,
    }


def check_case(
    name: str,
    training_tables: tuple[Table, ...],
    heldout_target: Table,
    *,
    enumerate_all_maps: bool,
) -> dict:
    # Task IDs expose neither primitive names nor a program decomposition.
    training_tasks = {f"task_{i:02d}": table for i, table in enumerate(training_tables)}
    support = ((0, heldout_target[0]),)
    q = len(heldout_target)
    fitting, checked = fit_libraries(training_tasks, enumerate_all_maps=enumerate_all_maps)
    audits = [audit_library(library, training_tasks, support, heldout_target) for library in fitting]
    assert len(set(training_tables)) == 5
    assert all(sorted(table) == list(range(q)) for table in training_tables)
    identity = tuple(range(q))
    assert all(first != second and identity not in (first, second) for first, second in fitting)
    assert all(len(set(module)) == q for library in fitting for module in library)

    query_inputs = tuple(range(1, q))
    support_constant_prediction = (support[0][1],) * q
    return {
        "name": name,
        "domain_size": q,
        "learner_visible_training_tasks_full_tables": training_tasks,
        "heldout_task_id": "task_05",
        "learner_visible_heldout_support": support,
        "evaluation_only_heldout_query": [(x, heldout_target[x]) for x in query_inputs],
        "module_count": 2,
        "programs_execution_order": PROGRAMS,
        "actually_enumerated_ordered_libraries": checked,
        "enumerated_module_domain": "all_maps" if enumerate_all_maps else "permutations",
        "full_unrestricted_ordered_library_count": (q ** q) ** 2,
        "zero_training_error_libraries": len(fitting),
        "zero_training_error_libraries_that_realize_new_task": sum(a["target_realizable_by_library"] for a in audits),
        "mean_new_task_query_error_uniform_over_fitting_libraries_and_support_ties":
            sum(a["new_task_query_error_uniform_over_support_ties"] for a in audits) / len(audits),
        "library_audits": audits,
        "controls": {
            "no_composition_two_modules_max_exact_tasks": 2,
            "no_composition_two_modules_total_distinct_training_tasks": 5,
            "identity_plus_one_arbitrary_module_max_distinct_length_one_two_functions": 3,
            "duplicate_modules_max_distinct_length_one_two_functions": 2,
            "single_arbitrary_task_blind_module_max_distinct_length_one_two_functions": 2,
            "zero_fit_libraries_containing_identity": 0,
            "zero_fit_libraries_with_duplicate_modules": 0,
            "support_fitted_constant_new_task_query_error":
                error_on(support_constant_prediction, heldout_target, query_inputs),
        },
    }


def run_checks() -> dict:
    # Fixtures are output tables. Their generating programs are not learner input.
    positive = check_case(
        "five_state_positive",
        (
            (3, 0, 1, 4, 2),
            (0, 1, 4, 2, 3),
            (4, 3, 0, 2, 1),
            (0, 1, 3, 4, 2),
            (3, 0, 2, 1, 4),
        ),
        (2, 0, 1, 3, 4),
        enumerate_all_maps=False,
    )
    negative = check_case(
        "four_state_ambiguous_basis",
        (
            (1, 2, 3, 0),
            (0, 3, 2, 1),
            (2, 3, 0, 1),
            (0, 1, 2, 3),
            (1, 0, 3, 2),
        ),
        (3, 2, 1, 0),
        enumerate_all_maps=True,
    )
    assert positive["actually_enumerated_ordered_libraries"] == 14_400
    assert positive["zero_training_error_libraries"] == 2
    assert positive["zero_training_error_libraries_that_realize_new_task"] == 2
    assert positive["mean_new_task_query_error_uniform_over_fitting_libraries_and_support_ties"] == 0
    for audit in positive["library_audits"]:
        assert len(audit["support_selected_programs_execution_order"]) == 1
        assert audit["selected_programs_all_unseen_in_training"]
        assert all(len(uses) >= 3 for uses in audit["training_task_uses_per_module"].values())
        assert len(audit["removed_call_ablations"]) == 2
        assert all(ablation["query_error"] > 0 for ablation in audit["removed_call_ablations"])
    assert negative["actually_enumerated_ordered_libraries"] == 65_536
    assert negative["zero_training_error_libraries"] == 4
    assert negative["zero_training_error_libraries_that_realize_new_task"] == 2
    assert positive["controls"]["support_fitted_constant_new_task_query_error"] == 1

    constant_target = (2,) * 5
    constant_control = {
        "target_full_table": constant_target,
        "support": ((0, 2),),
        "query_inputs": (1, 2, 3, 4),
        "constant_predictor_query_error": error_on(constant_target, constant_target, (1, 2, 3, 4)),
        "interpretation": "A constant target permits zero-loss constant prediction; accuracy alone is then not evidence of useful composition.",
    }
    return {
        "schema_version": 1,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "method": "Exact finite library/program enumeration; no gradients or neural training.",
        "architecture": {
            "encoder_and_decoder": "identity; no trainable bypass",
            "modules": "two task-blind unary maps from the observed finite state space to itself",
            "program": "task-constant sequence of one or two module indices; no additional constants, task inputs, or hidden state",
            "heldout_adaptation": "choose program from support only; module tables remain frozen",
            "tie_rule": "uniform over all minimum-support-error programs, reported exactly in expectation",
        },
        "full_map_completeness_argument": (
            "Five distinct training maps are bijections. On a finite state space, a composition "
            "containing a noninjective endomap is noninjective. If either library module were "
            "noninjective, at most the other module and its square could be bijections: only two "
            "distinct bijections, insufficient for five tasks. Every zero-loss unrestricted "
            "library therefore consists of permutations, so the positive permutation enumeration "
            "is complete for zero-loss solutions. The negative case also directly enumerates all maps."
        ),
        "scope": [
            "Training tasks provide full tables; the new task alone has one support pair and disjoint query inputs.",
            "No underlying variable labels, primitive labels, or task programs are supplied to search.",
            "Fixtures have known generators for checking, but search receives only opaque task tables.",
            "No-composition bound compares two task-blind table modules selected directly, not an unrestricted task-conditioned monolith.",
            "Positive success establishes an exact finite example, not general identifiability or neural trainability.",
            "The ambiguous-basis case shows that perfect composition fit on observed tasks need not determine useful new-task compositions.",
            "The finite-interface restrictions forbid an external instruction channel; unrestricted encoders or larger state interfaces can reopen shortcuts.",
        ],
        "positive": positive,
        "negative": negative,
        "constant_target_control": constant_control,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).parent / "results" / "frozen_composition_transfer_20261102.json",
    )
    args = parser.parse_args()
    results = run_checks()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for label in ("positive", "negative"):
        case = results[label]
        print(
            f"{label}: checked {case['actually_enumerated_ordered_libraries']:,} libraries; "
            f"{case['zero_training_error_libraries']} fit five observed tasks; "
            f"{case['zero_training_error_libraries_that_realize_new_task']} realize the new task; "
            f"mean query error={case['mean_new_task_query_error_uniform_over_fitting_libraries_and_support_ties']:.6g}"
        )
    print(f"source_sha256={results['source_sha256']}")
    print(f"results={args.output.resolve()}")


if __name__ == "__main__":
    main()
