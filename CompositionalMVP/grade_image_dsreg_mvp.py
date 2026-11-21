"""Post-training grader: private factors never enter any learner.

Reads frozen artifacts, fits label-based maps on training factors for scoring
only, and writes a separate grading report. It cannot train/select checkpoints
or modify encoder, DSReg, code, or reuse artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def moments(values):
    x = np.asarray(values, dtype=np.float64)
    covariance = np.atleast_2d(np.cov(x.T))
    off = covariance - np.diag(np.diag(covariance))
    return dict(mean=x.mean(0).tolist(), variance=x.var(0).tolist(),
                covariance=covariance.tolist(),
                covariance_eigenvalues=np.linalg.eigvalsh(covariance).tolist(),
                max_absolute_mean=float(np.abs(x.mean(0)).max()),
                max_absolute_offdiagonal_covariance=float(np.abs(off).max()))


def scores(prediction, truth):
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    mse = np.square(prediction-truth).mean(0)
    variance = truth.var(0)
    r2 = 1-mse/np.maximum(variance, 1e-15)
    return dict(per_factor_r2=r2.tolist(), mean_r2=float(r2.mean()),
                worst_r2=float(r2.min()), per_factor_mse=mse.tolist(),
                per_factor_truth_variance=variance.tolist())


def fit_grading_maps(code, factors):
    """Hungarian assignment and affine fits use TRAINING factors exclusively."""
    h, z = np.asarray(code, dtype=np.float64), np.asarray(factors, dtype=np.float64)
    hc, zc = h-h.mean(0), z-z.mean(0)
    correlation = (hc.T@zc)/np.maximum(
        np.sqrt(np.square(hc).sum(0)[:, None]*np.square(zc).sum(0)[None, :]), 1e-15)
    code_ids, factor_ids = linear_sum_assignment(-np.abs(correlation))
    assignment = {int(factor): int(coordinate) for coordinate, factor in zip(code_ids, factor_ids)}
    matches = []
    for factor in range(z.shape[1]):
        if factor not in assignment:
            matches.append(dict(factor=factor, coordinate=None, slope=0., intercept=float(z[:, factor].mean())))
            continue
        coordinate = assignment[factor]
        slope = float((hc[:, coordinate]*zc[:, factor]).sum()/max(
            float(np.square(hc[:, coordinate]).sum()), 1e-15))
        matches.append(dict(factor=factor, coordinate=coordinate, slope=slope,
                            sign=1 if slope >= 0 else -1,
                            intercept=float(z[:, factor].mean()-slope*h[:, coordinate].mean()),
                            training_correlation=float(correlation[coordinate, factor])))
    design = np.column_stack([np.ones(len(h)), h])
    full_linear = np.linalg.lstsq(design, z, rcond=None)[0]
    return matches, full_linear


def predict_matched(code, matches):
    return np.column_stack([
        np.full(len(code), match["intercept"]) if match["coordinate"] is None else
        code[:, match["coordinate"]]*match["slope"]+match["intercept"]
        for match in matches])


def grade_world(private):
    """World validity audit only; never supplies masks/derivatives to DSReg."""
    a, b, c, masks = [np.asarray(private[key], dtype=np.float64)
                       for key in ("a", "b", "c", "masks")]
    active = (np.abs(a)+np.abs(b)+np.abs(c)) > 0
    singular = np.linalg.svd(a, compute_uv=False)
    nonlinear_bound = float(np.linalg.norm(b, 2)+1.3*np.linalg.norm(c, 2))
    margin = float(singular[-1]-nonlinear_bound)
    distinct = len(set(map(tuple, active.T))) == active.shape[1]
    # In r_p=sum_i(a_pi*z_i+b_pi*tanh(z_i)+c_pi*sin(1.3*z_i)),
    # each active partial derivative has a nonconstant function of its own
    # independent coordinate whenever b_pi or c_pi is nonzero. This prevents
    # nontrivial constant linear cancellation as a function of the full state.
    witness = bool(np.all(((b != 0) | (c != 0))[active]))
    return dict(
        grading_only_true_dimension=int(a.shape[1]),
        observed_pixels=int(a.shape[0]),
        exact_support_sizes=active.sum(0).tolist(),
        pairwise_support_overlap=(active.astype(int).T@active.astype(int)).tolist(),
        distinct_exact_supports=distinct,
        coefficient_support_agrees_with_compact_masks=bool(np.array_equal(active, masks != 0)),
        linear_singular_values=singular.tolist(),
        nonlinear_lipschitz_upper_bound=nonlinear_bound,
        global_injectivity_margin=margin,
        globally_injective_mathematical_renderer=margin > 0,
        injectivity_argument="The pre-tanh state map is A*z+B*tanh(z)+C*sin(1.3*z); its lower Lipschitz bound is sigma_min(A)-||B||_2-1.3||C||_2>0. The outer scalar tanh map is strictly monotone in every pixel.",
        functional_no_cancellation_sufficient_condition=witness,
        no_cancellation_argument="At every active pixel/factor entry, nonzero B or C gives a nonconstant derivative function of that factor alone. Independent variation of coordinates precludes an identically zero nontrivial linear combination. The outer tanh derivative is a common strictly positive factor.",
        official_structural_assumptions_checked=distinct and witness,
        official_theorem_scope="Distinct footprints and functional no-cancellation hold for the mathematical renderer. The exact h=Qz premise and global minimization of the exact support-count objective are not established by finite neural training or local-regression L1 optimization.",
        oracle_jacobians_supplied_to_learner=False,
        hidden_coefficients_used_for="post-training world-validity audit only")


def grade_perception(path):
    config = json.loads((path/"config.json").read_text())
    dimension = json.loads((path/"dimension.json").read_text())
    private = np.load(path/"grading_only.npz")
    results = []
    for seed in config["seeds"]:
        info = json.loads((path/f"perception_seed{seed}.json").read_text())
        with np.load(path/f"codes_seed{seed}.npz") as code:
            record = dict(seed=seed, selected_step=info["selected_step"],
                          checkpoint_selection="unlabeled validation objective; factor labels never select checkpoints",
                          checkpoint_sha256=sha(path/f"perception_seed{seed}.pt"),
                          code_sha256=sha(path/f"codes_seed{seed}.npz"),
                          dsreg=info["dsreg"], bases={})
            for basis in ("unrotated", "dsreg"):
                matches, full = fit_grading_maps(code[f"train_a_{basis}"], private["train_factors_a"])
                entry = dict(train_fit_signed_permutation_affine=matches,
                             train_fit_full_linear_coefficients=full.tolist(), splits={})
                for split in ("train", "val", "test"):
                    h, z = code[f"{split}_a_{basis}"], private[f"{split}_factors_a"]
                    entry["splits"][split] = dict(
                        matched_affine=scores(predict_matched(h, matches), z),
                        full_linear=scores(np.column_stack([np.ones(len(h)), h])@full, z),
                        code_moments=moments(h))
                record["bases"][basis] = entry
            clean, noisy = code["test_a_dsreg"], code["test_fresh_noise_dsreg"]
            delta = noisy-clean
            record["fresh_observation_noise"] = dict(
                fitting_or_selection_uses_noise=False, input_noise_std=.002,
                clean_code_moments=moments(clean), noisy_code_moments=moments(noisy),
                delta_moments=moments(delta),
                per_coordinate_mean_squared_change=np.square(delta).mean(0).tolist(),
                per_coordinate_change_mse_over_clean_variance=(np.square(delta).mean(0)/clean.var(0)).tolist(),
                noisy_factor_scores=scores(predict_matched(noisy, record["bases"]["dsreg"]["train_fit_signed_permutation_affine"]), private["test_factors_a"]))
            invariance = {}
            for split in ("val", "test"):
                old = record["bases"]["unrotated"]["splits"][split]["full_linear"]["per_factor_r2"]
                new = record["bases"]["dsreg"]["splits"][split]["full_linear"]["per_factor_r2"]
                invariance[split] = float(np.max(np.abs(np.asarray(old)-new)))
            record["full_linear_rotation_invariance"] = dict(
                maximum_per_factor_r2_difference=invariance,
                tolerance=1e-5, passed=all(value < 1e-5 for value in invariance.values()))
            test_score = record["bases"]["dsreg"]["splits"]["test"]["matched_affine"]
            record["factor_recovery_criteria"] = dict(
                mean_r2_at_least=.95, worst_r2_at_least=.9,
                mean_r2=test_score["mean_r2"], worst_r2=test_score["worst_r2"],
                passed=test_score["mean_r2"] >= .95 and test_score["worst_r2"] >= .9)
            assert record["checkpoint_sha256"] == info["checkpoint_sha256"]
            assert record["code_sha256"] == info["codes_sha256"]
            results.append(record)
    summary = {}
    for basis in ("unrotated", "dsreg"):
        values = [r["bases"][basis]["splits"]["test"]["matched_affine"] for r in results]
        summary[basis] = dict(mean_test_factor_r2=float(np.mean([v["mean_r2"] for v in values])),
                              seed_mean_test_factor_r2=[v["mean_r2"] for v in values],
                              worst_test_factor_r2=float(min(v["worst_r2"] for v in values)))
    report = dict(
        purpose="Grading-only audit; no output is an input to any learner",
        factor_matching="Hungarian assignment maximizes absolute training-factor correlation; separate one-dimensional affine slopes/intercepts are fitted on training factors only and frozen for validation/test scoring",
        criterion_timing="Thresholds requested for grading after the fixed training run; they did not select architecture, dimension, checkpoint, seed, or library",
        criterion_passed_all_seeds=all(r["factor_recovery_criteria"]["passed"] for r in results),
        estimated_dimension=dimension["dimension"], true_dimension_grading_only=int(private["train_factors_a"].shape[1]),
        dimension_correct=dimension["dimension"] == private["train_factors_a"].shape[1],
        dimension_uses_factor_labels=False,
        supervision_boundary="Encoder uses whole raw paired images only; its global pixel mean/std are observation statistics. DSReg uses frozen learned codes and raw training images. The private labels/coefficients/program names are opened only by this grader. Source task outcomes train the reuse library only after perception is frozen.",
        world_validity=grade_world(private), summary=summary, seeds=results,
        provenance=dict(private_grading_sha256=sha(path/"grading_only.npz"),
                        private_programs_sha256=sha(path/"grading_only_programs.json"),
                        config_sha256=sha(path/"config.json"),
                        dimension_sha256=sha(path/"dimension.json"),
                        grader_sha256=sha(__file__),
                        learner_source_sha256=config["source_sha256"]))
    private.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = grade_perception(args.output)
    (args.output/"perception_grading.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(summary=report["summary"], criterion_passed_all_seeds=report["criterion_passed_all_seeds"]), indent=2))


if __name__ == "__main__":
    main()
