"""Lightweight correctness tests for Stage B.1 nonlinear holdout paths."""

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
    DEFAULT_SEED,
    DEFAULT_TEST_N,
    DEFAULT_TRAIN_N,
    STAGE_B1_HOLDOUT_SEED,
    FittedTLearnerFamily,
    FittedXLearnerFamily,
    fit_family_scores,
    incrementality_capture,
    ipw_pseudo_outcome,
    make_disjoint_split,
    make_lgbm_classifier,
    make_lgbm_regressor,
    make_logistic_classifier,
    make_ridge_regressor,
    make_stage_b1_splits,
    make_synthetic_randomized_experiment,
    normalized_policy_value,
    normalized_random_baseline,
    policy_value,
    positive_class_proba,
    selection_mask,
    targeting_overlap,
    x_learner_blend,
)


class TestStageB1Splits(unittest.TestCase):
    def test_exact_reconstruction_of_stage_b_train(self) -> None:
        n = 50_000
        train_n, test_n = 5_000, 10_000
        train_ref, test_ref = make_disjoint_split(n, train_n=train_n, test_n=test_n, seed=DEFAULT_SEED)
        train, stage_b_test, new_hold = make_stage_b1_splits(
            n, train_n=train_n, test_n=test_n, stage_b_seed=DEFAULT_SEED, holdout_seed=STAGE_B1_HOLDOUT_SEED
        )
        np.testing.assert_array_equal(train, train_ref)
        np.testing.assert_array_equal(stage_b_test, test_ref)
        self.assertEqual(len(new_hold), test_n)

    def test_new_holdout_independent_of_stage_b_sets(self) -> None:
        n = 50_000
        train, stage_b_test, new_hold = make_stage_b1_splits(
            n, train_n=5_000, test_n=10_000, stage_b_seed=7, holdout_seed=43
        )
        self.assertEqual(np.intersect1d(train, new_hold).size, 0)
        self.assertEqual(np.intersect1d(stage_b_test, new_hold).size, 0)
        self.assertEqual(np.intersect1d(train, stage_b_test).size, 0)

    def test_holdout_seed_differs_from_stage_b(self) -> None:
        self.assertNotEqual(STAGE_B1_HOLDOUT_SEED, DEFAULT_SEED)
        self.assertEqual(STAGE_B1_HOLDOUT_SEED, 43)
        self.assertEqual(DEFAULT_TRAIN_N, 500_000)
        self.assertEqual(DEFAULT_TEST_N, 2_000_000)


class TestSharedEvaluationAndFamilies(unittest.TestCase):
    def test_shared_evaluation_population_and_training_only_fit(self) -> None:
        X, t, y, _, _ = make_synthetic_randomized_experiment(n=3000, e=0.5, seed=3)
        train = np.arange(2000)
        test = np.arange(2000, 3000)
        scores_lin, notes_lin = fit_family_scores(X[train], t[train], y[train], X[test], family="linear")
        scores_lgb, notes_lgb = fit_family_scores(X[train], t[train], y[train], X[test], family="lgbm")
        self.assertTrue(notes_lin["x_reuses_t_outcome_models"])
        self.assertTrue(notes_lgb["x_reuses_t_outcome_models"])
        for scores in (scores_lin, scores_lgb):
            lengths = {k: len(v) for k, v in scores.items()}
            self.assertEqual(len(set(lengths.values())), 1)
            self.assertEqual(next(iter(lengths.values())), 1000)
            for v in scores.values():
                self.assertTrue(np.all(np.isfinite(v)))

    def test_positive_class_probability_extraction(self) -> None:
        X, t, y, _, _ = make_synthetic_randomized_experiment(n=800, e=0.5, seed=5)
        clf = make_logistic_classifier()
        clf.fit(X[t == 1], y[t == 1])
        p = positive_class_proba(clf, X[:50])
        self.assertEqual(p.shape, (50,))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        np.testing.assert_allclose(p, clf.predict_proba(X[:50])[:, 1])

        lgbm = make_lgbm_classifier()
        lgbm.fit(X[t == 1], y[t == 1])
        p2 = positive_class_proba(lgbm, X[:50])
        self.assertEqual(p2.shape, (50,))
        self.assertTrue(np.all((p2 >= 0) & (p2 <= 1)))
        self.assertTrue(np.all(np.isfinite(p2)))

    def test_nonlinear_x_learner_pseudo_effects_and_blend(self) -> None:
        X, t, y, _, _ = make_synthetic_randomized_experiment(n=1500, e=0.85, seed=9)
        t_model = FittedTLearnerFamily(make_classifier=make_lgbm_classifier, family="lgbm").fit(X, t, y)
        x_model = FittedXLearnerFamily(
            make_classifier=make_lgbm_classifier,
            make_regressor=make_lgbm_regressor,
            family="lgbm",
            e=BENCHMARK_E,
        ).fit(X, t, y, t_learner=t_model)
        self.assertTrue(x_model.reused_t_models_)
        # Manual pseudo-effects on treated arm
        mu0_t = positive_class_proba(t_model.m0, X[t == 1])
        d1 = y[t == 1] - mu0_t
        self.assertTrue(np.all(np.isfinite(d1)))
        manual = x_learner_blend(x_model.predict_tau0(X), x_model.predict_tau1(X), e=BENCHMARK_E)
        np.testing.assert_allclose(x_model.predict_cate(X), manual)
        # Canonical not swapped
        swapped = BENCHMARK_E * x_model.predict_tau1(X) + (1 - BENCHMARK_E) * x_model.predict_tau0(X)
        self.assertFalse(np.allclose(manual, swapped))


class TestPolicyHelpers(unittest.TestCase):
    def test_equal_budgets_and_full_targeting(self) -> None:
        rng = np.random.default_rng(0)
        n = 1000
        z = rng.normal(size=n)
        ties = np.arange(n)
        scores = {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
        for k in (0.1, 0.2, 0.3):
            sizes = [int(selection_mask(s, k, ties).sum()) for s in scores.values()]
            self.assertEqual(len(set(sizes)), 1)
            self.assertEqual(sizes[0], int(np.floor(k * n)))
        mean_z = float(z.mean())
        for s in scores.values():
            self.assertAlmostEqual(policy_value(selection_mask(s, 1.0, ties), z), mean_z, places=12)

    def test_decile_matches_top10_targeting(self) -> None:
        rng = np.random.default_rng(1)
        n = 1000
        scores = rng.normal(size=n)
        ties = np.arange(n)
        mask_10 = selection_mask(scores, 0.10, ties)
        order = np.lexsort((ties, -scores))
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n)
        decile = np.minimum(10, 10 - (ranks * 10) // n)
        self.assertTrue(np.array_equal(decile == 10, mask_10))

    def test_targeting_overlap(self) -> None:
        n = 100
        ties = np.arange(n)
        # Identical rankings → Jaccard 1
        s = np.linspace(1, 0, n)
        masks = {
            "a": selection_mask(s, 0.2, ties),
            "b": selection_mask(s, 0.2, ties),
            "c": selection_mask(-s, 0.2, ties),
        }
        jaccard, shared = targeting_overlap(masks)
        self.assertAlmostEqual(jaccard.loc["a", "b"], 1.0)
        self.assertAlmostEqual(shared.loc["a", "b"], 1.0)
        self.assertLess(jaccard.loc["a", "c"], 0.05)

    def test_incrementality_capture(self) -> None:
        self.assertAlmostEqual(incrementality_capture(0.2, 1.0), 0.2)
        self.assertTrue(np.isnan(incrementality_capture(0.2, 0.0)))
        # May exceed 1 — do not clip
        self.assertAlmostEqual(incrementality_capture(1.5, 1.0), 1.5)

    def test_normalized_policy_value_and_random(self) -> None:
        t = np.array([1, 1, 1, 0, 0, 0], dtype=int)
        y = np.array([1, 0, 1, 0, 0, 1], dtype=int)
        mask = np.array([True, True, True, True, True, True])
        # DIM = 2/3 - 1/3 = 1/3; k=0.5 → 1/6
        g = normalized_policy_value(mask, t, y, budget=0.5)
        self.assertAlmostEqual(g, 0.5 * (2 / 3 - 1 / 3))
        g_rand = normalized_random_baseline(t, y, budget=0.5)
        self.assertAlmostEqual(g_rand, g)

    def test_linear_family_matches_legacy_blend_contract(self) -> None:
        X, t, y, _, _ = make_synthetic_randomized_experiment(n=1200, e=0.85, seed=4)
        t_model = FittedTLearnerFamily(make_classifier=make_logistic_classifier, family="linear").fit(X, t, y)
        x_model = FittedXLearnerFamily(
            make_classifier=make_logistic_classifier,
            make_regressor=make_ridge_regressor,
            family="linear",
            e=0.85,
        ).fit(X, t, y, t_learner=t_model)
        z = ipw_pseudo_outcome(t, y, e=0.85)
        ties = np.arange(len(z))
        # All policies same n at budget
        scores = {
            "response": t_model.predict_mu1(X),
            "t": t_model.predict_cate(X),
            "x": x_model.predict_cate(X),
        }
        n_sel = int(selection_mask(scores["response"], 0.2, ties).sum())
        for s in scores.values():
            self.assertEqual(int(selection_mask(s, 0.2, ties).sum()), n_sel)
        self.assertAlmostEqual(policy_value(selection_mask(scores["t"], 1.0, ties), z), float(z.mean()))


if __name__ == "__main__":
    unittest.main()
