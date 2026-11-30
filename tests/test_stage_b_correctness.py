"""Lightweight correctness tests for Stage B holdout evaluation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.estimation.holdout import (  # noqa: E402
    BENCHMARK_E,
    FEATURE_COLS,
    FORBIDDEN_FEATURE_COLS,
    FittedTLearner,
    FittedXLearner,
    analytical_random_value,
    area_vs_random,
    assert_feature_cols,
    cumulative_policy_curve,
    ipw_pseudo_outcome,
    make_disjoint_split,
    make_synthetic_randomized_experiment,
    paired_difference_ci,
    paired_policy_comparisons,
    policy_value,
    ranking_order,
    selection_mask,
    x_learner_blend,
)


class TestSplitAndFeatures(unittest.TestCase):
    def test_disjoint_train_test_indices(self) -> None:
        train_idx, test_idx = make_disjoint_split(10_000, train_n=1_000, test_n=2_000, seed=7)
        self.assertEqual(len(train_idx), 1_000)
        self.assertEqual(len(test_idx), 2_000)
        self.assertEqual(len(np.intersect1d(train_idx, test_idx)), 0)
        self.assertTrue(np.all(np.diff(train_idx) > 0) or len(train_idx) <= 1)

    def test_features_exclude_treatment_outcomes_exposure(self) -> None:
        assert_feature_cols(FEATURE_COLS)
        for col in FORBIDDEN_FEATURE_COLS:
            with self.assertRaises(ValueError):
                assert_feature_cols(list(FEATURE_COLS) + [col])


class TestLearnersAndFormulas(unittest.TestCase):
    def test_training_only_fit_predict_separation(self) -> None:
        X, t, y, _, _ = make_synthetic_randomized_experiment(n=2000, seed=1)
        train = np.arange(1500)
        test = np.arange(1500, 2000)
        t_model = FittedTLearner().fit(X[train], t[train], y[train])
        x_model = FittedXLearner(e=0.5).fit(X[train], t[train], y[train], t_learner=t_model)
        # Predictions on held-out rows must run without refitting and without train leakage API
        cate_t = t_model.predict_cate(X[test])
        cate_x = x_model.predict_cate(X[test])
        mu1 = t_model.predict_mu1(X[test])
        self.assertEqual(cate_t.shape, (500,))
        self.assertEqual(cate_x.shape, (500,))
        self.assertEqual(mu1.shape, (500,))
        self.assertTrue(x_model.reused_t_models_)

    def test_x_learner_canonical_blend(self) -> None:
        tau0 = np.array([1.0, 2.0, 3.0])
        tau1 = np.array([10.0, 20.0, 30.0])
        e = 0.85
        got = x_learner_blend(tau0, tau1, e=e)
        expected = e * tau0 + (1 - e) * tau1
        np.testing.assert_allclose(got, expected)
        # Ensure we are NOT using the swapped legacy formula
        swapped = e * tau1 + (1 - e) * tau0
        self.assertFalse(np.allclose(got, swapped))

        X, t, y, _, _ = make_synthetic_randomized_experiment(n=1500, e=0.85, seed=2)
        model = FittedXLearner(e=e).fit(X, t, y)
        # Manual blend from components must match predict_cate
        manual = x_learner_blend(model.predict_tau0(X), model.predict_tau1(X), e=e)
        np.testing.assert_allclose(model.predict_cate(X), manual)

    def test_ipw_pseudo_outcome(self) -> None:
        t = np.array([1, 1, 0, 0], dtype=float)
        y = np.array([1, 0, 1, 0], dtype=float)
        e = 0.85
        z = ipw_pseudo_outcome(t, y, e=e)
        expected = np.array([1 / e, 0.0, -1 / (1 - e), 0.0])
        np.testing.assert_allclose(z, expected)


class TestPolicyMetrics(unittest.TestCase):
    def test_equal_targeting_budgets(self) -> None:
        n = 1000
        scores_a = np.linspace(0, 1, n)
        scores_b = np.linspace(1, 0, n)
        ties = np.arange(n)
        for k in (0.1, 0.2, 0.3):
            m_a = selection_mask(scores_a, k, ties)
            m_b = selection_mask(scores_b, k, ties)
            self.assertEqual(int(m_a.sum()), int(m_b.sum()))
            self.assertEqual(int(m_a.sum()), int(np.floor(k * n)))

    def test_policies_agree_at_full_targeting(self) -> None:
        rng = np.random.default_rng(0)
        n = 500
        z = rng.normal(size=n)
        ties = np.arange(n)
        scores = {
            "response": rng.normal(size=n),
            "t_learner": rng.normal(size=n),
            "x_learner": rng.normal(size=n),
        }
        mean_z = float(z.mean())
        for name, s in scores.items():
            g = policy_value(selection_mask(s, 1.0, ties), z)
            self.assertAlmostEqual(g, mean_z, places=12)
        fracs, vals = cumulative_policy_curve(scores["t_learner"], z, ties, grid=np.array([0.0, 1.0]))
        self.assertAlmostEqual(vals[0], 0.0, places=12)
        self.assertAlmostEqual(vals[-1], mean_z, places=12)

    def test_analytical_random_baseline_linear(self) -> None:
        mean_z = 0.012
        for k in (0.0, 0.1, 0.2, 0.5, 1.0):
            self.assertAlmostEqual(analytical_random_value(mean_z, k), k * mean_z)
        fracs = np.linspace(0, 1, 11)
        random_curve = fracs * mean_z
        # Area vs itself is ~0
        self.assertAlmostEqual(area_vs_random(fracs, random_curve, mean_z), 0.0, places=12)

    def test_paired_policy_difference(self) -> None:
        z = np.array([1.0, 2.0, 3.0, 4.0])
        a = np.array([1.0, 0.0, 1.0, 0.0]) * z
        b = np.array([0.0, 1.0, 0.0, 1.0]) * z
        ci = paired_difference_ci(a, b)
        self.assertAlmostEqual(ci["estimate"], float((a - b).mean()))
        # Known SE for this tiny vector
        d = a - b
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        self.assertAlmostEqual(ci["se"], se)

    def test_tie_break_independent_of_treatment_outcome(self) -> None:
        scores = np.array([1.0, 1.0, 0.5, 0.5])
        ties = np.array([3, 1, 2, 0])  # not related to t/y
        order = ranking_order(scores, ties)
        # Among score=1, lower tie_key first when sorting ascending secondary -> lexsort
        # lexsort((ties, -scores)): primary -scores, secondary ties ascending
        np.testing.assert_array_equal(order[:2], np.array([1, 0]))

    def test_ranking_primary_score_desc_with_index_tiebreak(self) -> None:
        """Explicit check: scores primary (desc); row index only breaks ties."""
        # Deliberately unordered positions; two tied top scores; low score first in array
        scores = np.array([0.2, 0.9, 0.4, 0.9, 0.1])
        row_index = np.array([50, 40, 10, 20, 99])
        order = ranking_order(scores, row_index)
        # Top: both score 0.9 — smaller row_index first → idx 3 (20) then idx 1 (40)
        np.testing.assert_array_equal(order, np.array([3, 1, 2, 0, 4]))
        # Wrong NumPy key order (as once mis-documented) must not be used
        wrong = np.lexsort((-scores, row_index))
        self.assertFalse(np.array_equal(order, wrong))
        # Top-40% mask must be the two highest scores
        mask = selection_mask(scores, 0.4, row_index)
        np.testing.assert_array_equal(np.where(mask)[0], np.array([1, 3]))
        self.assertTrue(mask[3] and mask[1])
        self.assertFalse(mask[0] or mask[2] or mask[4])


class TestSyntheticExperiment(unittest.TestCase):
    def test_metric_behavior_on_synthetic_rct(self) -> None:
        X, t, y, true_cate, true_ate_arr = make_synthetic_randomized_experiment(
            n=6000, e=0.5, seed=11
        )
        z = ipw_pseudo_outcome(t, y, e=0.5)
        # IPW mean should be near true ATE (loose tolerance: binary noise)
        self.assertLess(abs(float(z.mean()) - float(true_ate_arr[0])), 0.05)

        # Ranking by true CATE should beat random at 20% (in expectation / usually)
        ties = np.arange(len(z))
        mask = selection_mask(true_cate, 0.2, ties)
        g_true = policy_value(mask, z)
        g_rand = analytical_random_value(float(z.mean()), 0.2)
        self.assertGreater(g_true, g_rand)

        # Full targeting equals mean Z for any scores
        junk = np.random.default_rng(0).normal(size=len(z))
        self.assertAlmostEqual(policy_value(selection_mask(junk, 1.0, ties), z), float(z.mean()))

        # Paired comparison helper returns expected contrasts
        scores = {"response": X[:, 0], "t_learner": true_cate, "x_learner": true_cate}
        comps = paired_policy_comparisons(scores, z, ties, budgets=(0.2,))
        self.assertIn("t_learner_minus_random_analytical", set(comps["contrast"]))


if __name__ == "__main__":
    unittest.main()
