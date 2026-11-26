import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.interaction_heads import (GROUPS, MATCHINGS, fit_heads, evaluate_head,
    transform_dictionary, products, prepare_head, fit_linear, predict, sorted_group)


class InteractionContracts(unittest.TestCase):
    def test_exact_gaussian_accessibility_budget(self):
        # Equal-weight quadrature: masses (1,4,1)/6 at (-sqrt(3),0,sqrt(3)).
        nodes = [-np.sqrt(3), 0., 0., 0., 0., np.sqrt(3)]
        u = np.array(np.meshgrid(*([nodes]*4), indexing='ij')).reshape(4, -1).T
        paired = np.stack((u, u))
        norm, heads, candidates, _ = fit_heads(paired, paired, np.random.default_rng(7))
        base, p = transform_dictionary(paired, norm)
        self.assertEqual(len(MATCHINGS), 15)
        for h in candidates:
            result = evaluate_head(h, base, p, norm)
            np.testing.assert_allclose(result['product_errors'], .5, atol=1e-13)
        for name, h in heads.items():
            result = evaluate_head(h, base, p, norm)
            expected = 1. if name == 'base_only' else 0. if name == 'full_expansion' else .5
            self.assertAlmostEqual(result['mean_error'], expected, places=12)

    def test_sorted_matches_diagonal_optimum(self):
        correlation = np.array([.63, .36, .135, .28, .105, .06])
        scores = [np.sum((a @ np.diag(correlation) @ a.T)**2) for a in GROUPS]
        self.assertAlmostEqual(scores[sorted_group(correlation)], max(scores), places=14)

    def test_general_covariance_score_and_direct_regression(self):
        rng = np.random.default_rng(29)
        u = rng.normal(size=(2, 4000, 4))
        u[1] = .6*u[0]+.8*u[1]
        u = u @ np.array([[1, .4, 0, .1], [0, 2, .3, 0], [0, 0, .7, .2], [.1, 0, 0, 1]])
        norm, heads, _, _ = fit_heads(u, u, rng)
        base, p = transform_dictionary(u, norm)
        for head in heads.values():
            h = p @ head['effective_matrix'].T
            if not h.shape[-1]:
                continue
            x, y = h.reshape(-1, h.shape[-1]), h[::-1].reshape(-1, h.shape[-1])
            xc, yc = x-x.mean(0), y-y.mean(0)
            np.testing.assert_allclose(xc.T @ xc/len(x), np.eye(x.shape[1]), atol=1e-12)
            k = xc.T @ yc/len(x)
            result = evaluate_head(head, base, p, norm)
            self.assertAlmostEqual(result['head_prediction']['explained_variance'],
                                   np.sum(k*k)/x.shape[1], places=12)
            direct = np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]
            np.testing.assert_allclose(predict(head['head_prediction'], x),
                                       np.column_stack((x, np.ones(len(x)))) @ direct, atol=1e-12)

    def test_selection_is_label_free_and_coverage_constrained(self):
        rng = np.random.default_rng(31)
        fit = rng.normal(size=(2, 1000, 4))
        selection = rng.normal(size=(2, 1000, 4))
        original = fit.copy()
        norm, heads, candidates, info = fit_heads(fit, selection, rng)
        chosen = info['group_indices']['coverage_constrained']
        sorted_id = info['group_indices']['sorted_balanced']
        self.assertTrue(info['coverage_feasible'][chosen])
        self.assertTrue(info['coverage_feasible'][sorted_id])
        self.assertGreaterEqual(info['selection_scores'][chosen], info['selection_scores'][sorted_id])
        np.testing.assert_array_equal(original, fit)
        np.testing.assert_allclose(norm['product_mean'], products(fit).reshape(-1, 6).mean(0))
        self.assertTrue(all(h['matrix'].shape == (3, 6) for k, h in heads.items()
                            if k not in ('base_only', 'full_expansion')))


if __name__ == '__main__':
    unittest.main()
