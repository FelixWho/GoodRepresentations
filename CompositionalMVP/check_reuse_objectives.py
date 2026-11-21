"""Exact/small numerical counterexamples for proposed reuse objectives.

These are mathematical checks, not trained-world-model experiments. The
variables here define counterexamples; no latent labels are offered to a learner.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def entropy_bits(x):
    _, counts = np.unique(x, axis=0, return_counts=True)
    p = counts/counts.sum()
    return float(-(p*np.log2(p)).sum())


def sign_code_symmetry():
    states = np.array(list(itertools.product((-1., 1.), repeat=2)))
    target = np.column_stack([states, states[:, 0]*states[:, 1]])
    results = []
    for permutation in itertools.permutations(range(4)):
        u = states[list(permutation)]
        phi = np.column_stack([u, u[:, 0]*u[:, 1]])
        decoder = np.linalg.lstsq(phi, target, rcond=None)[0]
        encoder = np.linalg.lstsq(target, u, rcond=None)[0]
        reconstruction = phi@decoder
        reconstructed_u = reconstruction@encoder
        # Every permutation has uniform independent sign coordinates. Every
        # encoder chooses two distinct signed columns of the same observations.
        assert np.max(np.abs(target@encoder-u)) < 1e-12
        assert np.max(np.abs(reconstruction-target)) < 1e-12
        assert np.max(np.abs(reconstructed_u-u)) < 1e-12
        assert np.count_nonzero(np.abs(encoder)>1e-8) == 2
        assert np.count_nonzero(np.abs(decoder)>1e-8) == 3
        coordinate_bits = sum(entropy_bits(u[:, j:j+1]) for j in range(2))
        joint_bits = entropy_bits(u)
        assert coordinate_bits == joint_bits == 2.
        # At least one output contains the product, rather than a signed a/b.
        contains_product = bool(np.any(np.abs(encoder[2])>.5))
        # Six allowable short programs: +/-u1, +/-u2, +/-u1u2.
        programs = np.column_stack([phi, -phi])
        errors = {}
        for k in (1, 2, 3):
            task_errors = []
            for j in range(3):
                support_errors = []
                for support in itertools.product(range(4), repeat=k):
                    losses = np.mean(programs[list(support)] != target[list(support), j:j+1], axis=0)
                    tied = np.flatnonzero(losses == losses.min())
                    # Expected independent uniform query error, tie broken uniformly.
                    support_errors.append(float(np.mean(programs[:, tied] != target[:, j:j+1])))
                task_errors.append(float(np.mean(support_errors)))
            errors[str(k)] = float(np.mean(task_errors))
        results.append(dict(permutation=list(permutation), coordinate_bits=coordinate_bits,
                            joint_bits=joint_bits, encoder_nonzero=2, decoder_nonzero=3,
                            squared_reconstruction_error=float(np.mean((reconstruction-target)**2)),
                            contains_product=contains_product, few_shot_query_error=errors))
    assert sum(r["contains_product"] for r in results) == 16
    for k in ("1", "2", "3"):
        values = [r["few_shot_query_error"][k] for r in results]
        assert max(values)-min(values) < 1e-14
    return dict(number_of_bijections=24, axis_aligned_codes=8, product_entangled_codes=16,
                all_tie_on_rate_reconstruction_and_sparsity=True,
                all_pass_recombination_cycle=True,
                all_tie_on_balanced_few_shot_tasks=True,
                few_shot_error=results[0]["few_shot_query_error"],
                details=results)


def gaussian_task_rotation():
    rng = np.random.default_rng(20261102)
    d = 5
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    train = rng.normal(size=(16, d))
    query = rng.normal(size=(200, d))
    task_weights = rng.normal(size=(d, 100))
    target_train, target_query = train@task_weights, query@task_weights
    values = []
    for k in (1, 2, 4, 8, 16):
        errors, predictions, norms = [], [], []
        for r in (np.eye(d), rotation):
            x = train[:k]@r
            weights = np.linalg.solve(x.T@x+.1*np.eye(d), x.T@target_train[:k])
            prediction = query@r@weights
            errors.append(float(np.mean((prediction-target_query)**2)))
            predictions.append(prediction)
            norms.append(float(np.sum(weights**2)))
        discrepancy = float(np.max(np.abs(predictions[0]-predictions[1])))
        assert discrepancy < 1e-10
        assert abs(norms[0]-norms[1]) < 1e-9
        values.append(dict(support_examples=k, query_mse=errors,
                           prediction_max_difference=discrepancy,
                           readout_squared_norm=norms))
    return dict(note="Ridge-adapted linear tasks; rotation preserves isotropic Gaussian code distribution.",
                identical_few_shot_prediction=True, details=values)


def collapse_and_duplicates():
    states = np.array(list(itertools.product((-1., 1.), repeat=2)))
    target = np.column_stack([states, states[:, 0]*states[:, 1]])
    representations = dict(constant=np.zeros((4, 1)), single_factor=states[:, :1],
                           duplicate_factor=np.repeat(states[:, :1], 2, axis=1),
                           single_product=target[:, 2:3], full_factors=states)
    results = {}
    for name, code in representations.items():
        _, labels = np.unique(code, axis=0, return_inverse=True)
        prediction = np.empty_like(target)
        for label in np.unique(labels):
            selection = labels == label
            prediction[selection] = target[selection].mean(0)
        results[name] = dict(best_possible_reconstruction_mse=float(np.mean((prediction-target)**2)),
                             independently_coded_bits=sum(entropy_bits(code[:, j:j+1]) for j in range(code.shape[1])),
                             joint_information_bits=entropy_bits(code))
    assert results["constant"]["best_possible_reconstruction_mse"] == 1.
    for name in ("single_factor", "duplicate_factor", "single_product"):
        assert abs(results[name]["best_possible_reconstruction_mse"]-2/3) < 1e-12
    assert results["full_factors"]["best_possible_reconstruction_mse"] == 0.
    return results


def binary_entropy(p):
    if p in (0., 1.):
        return 0.
    return float(-p*np.log2(p)-(1-p)*np.log2(1-p))


def temporal_signs():
    # a_t = a_prev*eta, b_t = b_prev*xi, independent innovations.
    # Entangled innovation pair is (eta, eta*xi). The irreducible NLL cost of
    # modeling it as independent equals its mutual information.
    results = []
    for p, q in ((.1, .1), (.1, .5), (0., .1), (.5, .5), (0., 0.)):
        original = binary_entropy(p)+binary_entropy(q)
        product_flip = p+q-2*p*q
        factorized_entangled = binary_entropy(p)+binary_entropy(product_flip)
        gap = factorized_entangled-original
        assert gap > -1e-12
        results.append(dict(a_flip_probability=p, b_flip_probability=q,
                            original_conditional_bits=original,
                            entangled_factorized_conditional_bits=factorized_entangled,
                            excess_bits_per_transition=gap))
    assert results[0]["excess_bits_per_transition"] > .2
    assert all(abs(r["excess_bits_per_transition"]) < 1e-12 for r in results[1:])
    return dict(note="Illustrative discrete derivation, not a check of continuous identifiability theorems.",
                sufficient_temporal_signal_rejects_one_entanglement=True,
                symmetric_or_insufficient_variation_still_ties=True, details=results)


def exhaustive_overcomplete_temporal():
    """Enumerate EVERY lossless 4-state encoder into at most four binary slots.

    Ground-truth interaction is a_next=b*eta; b_next=a*b*xi. Both components
    have independent noise. The arbitrary encoder sees only opaque observed
    states. Score is best factorized conditional NLL + .01*factorized code rate.
    Full previous-state conditional models are allowed: no graph assumptions are used in
    this numerical test. Lossless reconstruction is a hard feasibility condition.
    """
    states = np.array(list(itertools.product((-1., 1.), repeat=2)))
    available = np.array(list(itertools.product((-1., 1.), repeat=4)))
    assignments = np.array(list(itertools.permutations(range(16), 4)))
    codes = available[assignments]  # candidates, input states, output slots
    plus = (codes == 1).astype(float)
    marginal = plus.mean(1)
    active = (np.ptp(codes, axis=1)>0).sum(1)
    ab = states[:, 0]*states[:, 1]
    product_slot = np.any(np.abs(np.einsum("nsi,s->ni", codes, ab)/4)>.999, axis=1)
    def h(p):
        # Avoid NaNs while preserving the exact entropy at p=0,1.
        q = np.clip(p, 1e-15, 1-1e-15)
        return np.where((p == 0) | (p == 1), 0., -p*np.log2(q)-(1-p)*np.log2(1-q))
    rate = h(marginal).sum(1)
    assert len(codes) == 43680
    assert np.min(rate) > 2.-1e-12
    means = np.column_stack([states[:, 1], states[:, 0]*states[:, 1]])
    summaries = []
    for p, q in ((.1, .1), (.1, .5), (0., .1), (.5, .5), (0., 0.)):
        transition = np.prod((1+np.array([1-2*p, 1-2*q])[None, None, :]*
                              means[:, None, :]*states[None, :, :])/2, axis=2)
        assert np.max(np.abs(transition.sum(0)-1)) < 1e-12
        conditional_plus = np.einsum("st,nti->nsi", transition, plus)
        conditional_cost = h(conditional_plus).sum(2).mean(1)
        joint_cost = binary_entropy(p)+binary_entropy(q)
        assert np.min(conditional_cost) >= joint_cost-1e-12
        cost = conditional_cost+.01*rate
        best = cost.min()
        optimal = np.isclose(cost, best, atol=1e-10, rtol=0.)
        result = dict(a_flip_probability=p, b_flip_probability=q,
                      total_lossless_encoders=len(codes), minimum_score_bits=float(best),
                      minimizing_encoders=int(optimal.sum()),
                      active_slots_among_minimizers=sorted(set(active[optimal].tolist())),
                      product_entangled_minimizers=int(np.sum(product_slot & optimal)),
                      joint_transition_entropy_bits=joint_cost,
                      minimum_entangled_score_bits=float(cost[product_slot].min()),
                      entangled_score_gap_bits=float(cost[product_slot].min()-best))
        # A single FOUR-valued slot is outside the binary-slot search class.
        # If allowed, it packs the state and makes factorization vacuous.
        transition_entropy = float(np.mean(-np.sum(transition*np.log2(np.maximum(transition, 1e-300)), axis=1)))
        packed_score = transition_entropy+.01*entropy_bits(np.arange(4)[:, None])
        assert abs(packed_score-best) < 1e-12
        result["single_four_valued_slot_score_bits"] = packed_score
        result["single_four_valued_slot_ties_optimum"] = True
        summaries.append(result)
    assert summaries[0]["minimizing_encoders"] == 192
    assert summaries[0]["product_entangled_minimizers"] == 0
    assert all(r["active_slots_among_minimizers"] == [2] for r in summaries)
    assert summaries[1]["product_entangled_minimizers"] > 0
    return dict(note="Exhaustive mathematical check, not neural optimization or a general identifiability theorem.",
                score="sum_i H(Z_next_i | Z_previous) + .01 sum_i H(Z_i), with injective encoding",
                supplied_code_capacity=4, supplied_true_dimension=False,
                fixed_slot_alphabet_size=2,
                limitation="One four-valued slot restores a packed-state optimum; variable cardinalities/count are not identified without the alphabet restriction.",
                transition="a_next=b*eta; b_next=a*b*xi", details=summaries)


def restricted_fidelity_guards():
    states = np.array(list(itertools.product((-1., 1.), repeat=2)))
    target = np.column_stack([states, states[:, 0]*states[:, 1]])
    # A single nonconstant coordinate plus any constants only provides affine
    # features under squarefree cross reconstruction. Even a 4-valued packed
    # state cannot meet the fidelity constraint.
    packed_errors = []
    for permutation in itertools.permutations((-3., -1., 1., 3.)):
        code = np.array(permutation)[:, None]
        design = np.column_stack([np.ones(4), code])
        fit = design@np.linalg.lstsq(design, target, rcond=None)[0]
        packed_errors.append(float(np.mean((fit-target)**2)))
    assert np.max(np.abs(np.array(packed_errors)-2/3)) < 1e-12
    # Stronger than any particular reconstruction architecture: arbitrary
    # conditional-mean decoding after ANY noninjective partition of 4 states.
    merged_errors = []
    for labels in itertools.product(range(4), repeat=4):
        if len(set(labels)) == 4:
            continue
        prediction = np.empty_like(target)
        labels = np.array(labels)
        for value in np.unique(labels):
            selection = labels == value
            prediction[selection] = target[selection].mean(0)
        merged_errors.append(float(np.mean((prediction-target)**2)))
    assert abs(min(merged_errors)-1/3) < 1e-12
    return dict(single_packed_coordinate_squarefree_mse=2/3,
                minimum_any_information_losing_code_mse=min(merged_errors),
                fidelity_below_one_third_ensures_injectivity=True,
                conditional_result="With squarefree fidelity <1/3, packing is excluded. At minimum rate, independent 4-state supports have cardinality4 or2x2; only the physical2x2 codes survive conditional independence at flips(.1,.1).",
                result_scope="Four-state noisy interacting toy only; does not prove transfer or neural optimization.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   sign_codes=sign_code_symmetry(), gaussian_tasks=gaussian_task_rotation(),
                   collapse_and_duplicates=collapse_and_duplicates(), temporal_signs=temporal_signs(),
                   exhaustive_overcomplete_temporal=exhaustive_overcomplete_temporal(),
                   restricted_fidelity_guards=restricted_fidelity_guards())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, indent=2))
    print("24 bijections checked: 16 entangled codes tie with the 8 axis-aligned codes.")
    print("All 24 tie on the balanced few-shot task family and pass recombination consistency.")
    print("Gaussian rotations tie on all five few-shot budgets.")
    for result in results["temporal_signs"]["details"]:
        print("Temporal flips", result["a_flip_probability"], result["b_flip_probability"],
              "excess factorized prediction bits", round(result["excess_bits_per_transition"], 6))
    for result in results["exhaustive_overcomplete_temporal"]["details"]:
        print("Overcomplete temporal", result)


if __name__ == "__main__":
    main()
