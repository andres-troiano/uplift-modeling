"""Holdout uplift targeting evaluation (Stage B / B.1).

Train/test protocol, corrected T-/X-Learners, IPW policy value, and paired CIs.
Stage B.1 adds base-learner family abstractions and a disjoint nonlinear holdout split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

FEATURE_COLS: List[str] = [f"f{i}" for i in range(12)]
FORBIDDEN_FEATURE_COLS: Tuple[str, ...] = ("treatment", "conversion", "visit", "exposure")
BENCHMARK_E: float = 0.85
DEFAULT_SEED: int = 42
DEFAULT_TRAIN_N: int = 500_000
DEFAULT_TEST_N: int = 2_000_000
DEFAULT_BUDGETS: Tuple[float, ...] = (0.10, 0.20, 0.30)

# Stage B.1: reconstruct Stage B train (seed 42); new holdout uses independent seed 43
STAGE_B1_HOLDOUT_SEED: int = 43
LGBM_FIXED_PARAMS: Dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 200,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": 4,
    "verbosity": -1,
    "deterministic": True,
    "force_row_wise": True,
}


def assert_feature_cols(x_cols: Sequence[str]) -> None:
    bad = [c for c in x_cols if c in FORBIDDEN_FEATURE_COLS]
    if bad:
        raise ValueError(f"Forbidden columns in model features: {bad}")
    if list(x_cols) != FEATURE_COLS:
        missing = [c for c in FEATURE_COLS if c not in x_cols]
        extra = [c for c in x_cols if c not in FEATURE_COLS]
        if missing or extra:
            raise ValueError(f"Expected features {FEATURE_COLS}; missing={missing} extra={extra}")


def make_disjoint_split(
    n_rows: int,
    train_n: int = DEFAULT_TRAIN_N,
    test_n: int = DEFAULT_TEST_N,
    seed: int = DEFAULT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample disjoint train/test row indices without replacement."""
    need = train_n + test_n
    if need > n_rows:
        raise ValueError(f"Need {need} rows but population has {n_rows}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_rows, size=need, replace=False)
    train_idx = np.sort(chosen[:train_n].astype(np.int64))
    test_idx = np.sort(chosen[train_n:].astype(np.int64))
    if np.intersect1d(train_idx, test_idx).size:
        raise RuntimeError("Train/test indices are not disjoint")
    return train_idx, test_idx


def make_stage_b1_splits(
    n_rows: int,
    train_n: int = DEFAULT_TRAIN_N,
    test_n: int = DEFAULT_TEST_N,
    stage_b_seed: int = DEFAULT_SEED,
    holdout_seed: int = STAGE_B1_HOLDOUT_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct Stage B train/test, then sample a new holdout from remaining rows.

    Returns ``(train_idx, stage_b_test_idx, new_holdout_idx)``.

    The training indices are *exactly* those from ``make_disjoint_split(..., seed=stage_b_seed)``.
    The new holdout is sampled uniformly without replacement from rows not in the Stage B
    train or Stage B test sets (sensitivity analysis used only that Stage B holdout).
    """
    train_idx, stage_b_test_idx = make_disjoint_split(
        n_rows, train_n=train_n, test_n=test_n, seed=stage_b_seed
    )
    excluded = np.union1d(train_idx, stage_b_test_idx)
    eligible_mask = np.ones(n_rows, dtype=bool)
    eligible_mask[excluded] = False
    eligible = np.flatnonzero(eligible_mask)
    if len(eligible) < test_n:
        raise ValueError(
            f"Need {test_n} holdout rows from {len(eligible)} eligible remaining rows"
        )
    rng = np.random.default_rng(holdout_seed)
    chosen_pos = rng.choice(len(eligible), size=test_n, replace=False)
    new_holdout_idx = np.sort(eligible[chosen_pos].astype(np.int64))
    if np.intersect1d(train_idx, new_holdout_idx).size:
        raise RuntimeError("New holdout intersects Stage B training set")
    if np.intersect1d(stage_b_test_idx, new_holdout_idx).size:
        raise RuntimeError("New holdout intersects Stage B test set")
    return train_idx, stage_b_test_idx, new_holdout_idx


def summarize_arm(
    treatment: np.ndarray,
    outcome: np.ndarray,
) -> Dict[str, float]:
    t = treatment.astype(np.int64)
    y = outcome.astype(np.int64)
    n = int(len(t))
    n_t = int((t == 1).sum())
    n_c = int((t == 0).sum())
    y_t = int(y[t == 1].sum())
    y_c = int(y[t == 0].sum())
    return {
        "n": n,
        "n_treat": n_t,
        "n_control": n_c,
        "treatment_rate": float(n_t / n) if n else float("nan"),
        "outcome_rate": float(y.mean()) if n else float("nan"),
        "outcome_count_treat": y_t,
        "outcome_count_control": y_c,
        "outcome_rate_treat": float(y_t / n_t) if n_t else float("nan"),
        "outcome_rate_control": float(y_c / n_c) if n_c else float("nan"),
    }


def ipw_pseudo_outcome(
    treatment: np.ndarray,
    outcome: np.ndarray,
    e: float = BENCHMARK_E,
) -> np.ndarray:
    """Horvitz–Thompson IPW pseudo-outcome Z = T Y / e - (1-T) Y / (1-e)."""
    if not (0.0 < e < 1.0):
        raise ValueError(f"Propensity e must be in (0,1); got {e}")
    t = treatment.astype(np.float64)
    y = outcome.astype(np.float64)
    return t * y / e - (1.0 - t) * y / (1.0 - e)


def analytical_random_value(mean_z: float, budget: float) -> float:
    """Expected incremental value of uniform random targeting at budget k: k * E[Z]."""
    if not (0.0 <= budget <= 1.0):
        raise ValueError(f"Budget must be in [0,1]; got {budget}")
    return float(budget * mean_z)


def ranking_order(scores: np.ndarray, tie_keys: np.ndarray) -> np.ndarray:
    """Descending score order with deterministic ties via ascending tie_keys.

    NumPy ``lexsort`` uses the *last* key as primary, so the call is
    ``np.lexsort((tie_keys, -scores))`` — not ``((-scores, tie_keys))``.
    """
    scores = np.asarray(scores, dtype=np.float64)
    tie_keys = np.asarray(tie_keys)
    return np.lexsort((tie_keys, -scores))


def selection_mask(
    scores: np.ndarray,
    budget: float,
    tie_keys: np.ndarray,
) -> np.ndarray:
    """Select top budget fraction; ties broken by tie_keys (independent of T,Y)."""
    n = len(scores)
    if not (0.0 <= budget <= 1.0):
        raise ValueError(f"Budget must be in [0,1]; got {budget}")
    n_sel = int(np.floor(budget * n + 1e-12))
    order = ranking_order(scores, tie_keys)
    mask = np.zeros(n, dtype=bool)
    if n_sel > 0:
        mask[order[:n_sel]] = True
    return mask


def policy_value(mask: np.ndarray, z: np.ndarray) -> float:
    """G(π) = (1/n) Σ π(X_i) Z_i : incremental outcomes per eligible user vs treat-nobody."""
    n = len(z)
    if n == 0:
        return float("nan")
    return float(np.mean(mask.astype(np.float64) * z))


def policy_value_per_selected(mask: np.ndarray, z: np.ndarray) -> float:
    """Incremental outcomes per selected user: (Σ π Z) / (Σ π)."""
    n_sel = int(mask.sum())
    if n_sel == 0:
        return float("nan")
    return float(np.sum(mask.astype(np.float64) * z) / n_sel)


def cumulative_policy_curve(
    scores: np.ndarray,
    z: np.ndarray,
    tie_keys: np.ndarray,
    grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cumulative G(π_k) over targeting fractions using IPW contributions of ranked units."""
    n = len(z)
    order = ranking_order(scores, tie_keys)
    z_sorted = z[order]
    cum_sum = np.concatenate([[0.0], np.cumsum(z_sorted)])
    if grid is None:
        # Dense enough for plotting / area without O(n) point clutter in figures
        grid = np.linspace(0.0, 1.0, 101)
    values = np.empty(len(grid), dtype=np.float64)
    for i, k in enumerate(grid):
        m = int(np.floor(float(k) * n + 1e-12))
        values[i] = cum_sum[m] / n
    return grid.astype(np.float64), values


def area_vs_random(fractions: np.ndarray, values: np.ndarray, mean_z: float) -> float:
    """∫_0^1 (G_policy(k) - k * E[Z]) dk via trapezoidal rule (area between curves)."""
    random_vals = fractions * mean_z
    return float(np.trapz(values - random_vals, fractions))


def paired_difference_ci(
    contrib_a: np.ndarray,
    contrib_b: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Paired CI for E[a-b] where a,b are per-observation policy contributions π Z.

    Conditional on fixed selection masks / scores (no refitting uncertainty).
    """
    d = np.asarray(contrib_a, dtype=np.float64) - np.asarray(contrib_b, dtype=np.float64)
    n = len(d)
    mean = float(d.mean()) if n else float("nan")
    if n < 2:
        se = float("nan")
    else:
        se = float(d.std(ddof=1) / np.sqrt(n))
    z = 1.959963984540054  # exact Φ^{-1}(0.975)
    half = z * se if np.isfinite(se) else float("nan")
    return {
        "estimate": mean,
        "se": se,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "n": float(n),
        "alpha": float(alpha),
    }


def _logit() -> LogisticRegression:
    return LogisticRegression(max_iter=1000, solver="lbfgs")


@dataclass
class FittedTLearner:
    """T-Learner with logistic base learners; fit on train, score on test."""

    m1: LogisticRegression = field(default_factory=_logit)
    m0: LogisticRegression = field(default_factory=_logit)
    fitted_: bool = False

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> "FittedTLearner":
        t = t.astype(np.int64)
        y = y.astype(np.int64)
        self.m1.fit(X[t == 1], y[t == 1])
        self.m0.fit(X[t == 0], y[t == 0])
        self.fitted_ = True
        return self

    def predict_mu1(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("T-Learner is not fitted")
        return self.m1.predict_proba(X)[:, 1]

    def predict_mu0(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("T-Learner is not fitted")
        return self.m0.predict_proba(X)[:, 1]

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        return self.predict_mu1(X) - self.predict_mu0(X)


@dataclass
class FittedXLearner:
    """X-Learner with logistic stage-1 and Ridge stage-2; canonical e-blend.

    τ(x) = e τ0(x) + (1 - e) τ1(x)
    with constant benchmark propensity e (default 0.85).
    """

    m1: LogisticRegression = field(default_factory=_logit)
    m0: LogisticRegression = field(default_factory=_logit)
    tau1: Ridge = field(default_factory=lambda: Ridge(alpha=1.0))
    tau0: Ridge = field(default_factory=lambda: Ridge(alpha=1.0))
    e: float = BENCHMARK_E
    fitted_: bool = False
    reused_t_models_: bool = False

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
        t_learner: Optional[FittedTLearner] = None,
    ) -> "FittedXLearner":
        t = t.astype(np.int64)
        y = y.astype(np.int64)
        if t_learner is not None:
            if not t_learner.fitted_:
                raise RuntimeError("Provided T-Learner is not fitted")
            self.m1 = t_learner.m1
            self.m0 = t_learner.m0
            self.reused_t_models_ = True
        else:
            self.m1.fit(X[t == 1], y[t == 1])
            self.m0.fit(X[t == 0], y[t == 0])
            self.reused_t_models_ = False

        # Imputed treatment effects (Künzel et al.)
        d1 = y[t == 1] - self.m0.predict_proba(X[t == 1])[:, 1]
        d0 = self.m1.predict_proba(X[t == 0])[:, 1] - y[t == 0]
        self.tau1.fit(X[t == 1], d1)
        self.tau0.fit(X[t == 0], d0)
        self.fitted_ = True
        return self

    def predict_tau1(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("X-Learner is not fitted")
        return self.tau1.predict(X)

    def predict_tau0(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("X-Learner is not fitted")
        return self.tau0.predict(X)

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        """Canonical blend: e * τ0 + (1-e) * τ1."""
        if not self.fitted_:
            raise RuntimeError("X-Learner is not fitted")
        tau1 = self.predict_tau1(X)
        tau0 = self.predict_tau0(X)
        return self.e * tau0 + (1.0 - self.e) * tau1


def x_learner_blend(tau0: np.ndarray, tau1: np.ndarray, e: float = BENCHMARK_E) -> np.ndarray:
    """Canonical X-Learner combination formula (pure function for tests)."""
    return e * np.asarray(tau0, dtype=np.float64) + (1.0 - e) * np.asarray(tau1, dtype=np.float64)


def decile_diagnostics(
    cate_hat: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    tie_keys: np.ndarray,
) -> pd.DataFrame:
    """Held-out deciles by predicted CATE (highest = decile 10)."""
    n = len(cate_hat)
    order = ranking_order(cate_hat, tie_keys)
    # Assign equal-size deciles in score-rank order
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    # decile 10 = top 10% predicted uplift
    decile = np.minimum(10, 10 - (ranks * 10) // n)

    rows = []
    t = treatment.astype(np.int64)
    y = outcome.astype(np.int64)
    for d in range(1, 11):
        sel = decile == d
        n_d = int(sel.sum())
        t_d = t[sel]
        y_d = y[sel]
        n_t = int((t_d == 1).sum())
        n_c = int((t_d == 0).sum())
        y_t = int(y_d[t_d == 1].sum()) if n_t else 0
        y_c = int(y_d[t_d == 0].sum()) if n_c else 0
        p_t = float(y_t / n_t) if n_t else float("nan")
        p_c = float(y_c / n_c) if n_c else float("nan")
        ate = p_t - p_c if (n_t and n_c) else float("nan")
        if n_t and n_c and np.isfinite(ate):
            se = float(np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c))
            ci_low, ci_high = ate - 1.96 * se, ate + 1.96 * se
        else:
            se = ci_low = ci_high = float("nan")
        rows.append(
            {
                "decile": d,
                "n": n_d,
                "n_treat": n_t,
                "n_control": n_c,
                "treatment_rate": float(n_t / n_d) if n_d else float("nan"),
                "outcome_count_treat": y_t,
                "outcome_count_control": y_c,
                "mean_predicted_cate": float(cate_hat[sel].mean()) if n_d else float("nan"),
                "observed_ate": ate,
                "se": se,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }
        )
    return pd.DataFrame(rows)


def evaluate_policies_at_budgets(
    scores_by_policy: Mapping[str, np.ndarray],
    z: np.ndarray,
    tie_keys: np.ndarray,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    mean_z: Optional[float] = None,
) -> pd.DataFrame:
    """Aggregate policy values at prespecified budgets (plus analytical random)."""
    if mean_z is None:
        mean_z = float(np.mean(z))
    n = len(z)
    rows = []
    for budget in budgets:
        n_sel = int(np.floor(budget * n + 1e-12))
        # Analytical random baseline
        g_rand = analytical_random_value(mean_z, budget)
        rows.append(
            {
                "policy": "random_analytical",
                "budget": float(budget),
                "n_selected": n_sel,
                "n_eligible": n,
                "g_per_eligible": g_rand,
                "g_per_selected": float(mean_z) if budget > 0 else float("nan"),
                "g_population_total": g_rand * n,
                "gain_vs_random": 0.0,
                "gain_vs_response": float("nan"),
            }
        )
        policy_g: Dict[str, float] = {"random_analytical": g_rand}
        masks: Dict[str, np.ndarray] = {}
        for name, scores in scores_by_policy.items():
            mask = selection_mask(scores, budget, tie_keys)
            if int(mask.sum()) != n_sel:
                raise RuntimeError(f"Budget mismatch for {name} at k={budget}")
            g = policy_value(mask, z)
            policy_g[name] = g
            masks[name] = mask
            rows.append(
                {
                    "policy": name,
                    "budget": float(budget),
                    "n_selected": n_sel,
                    "n_eligible": n,
                    "g_per_eligible": g,
                    "g_per_selected": policy_value_per_selected(mask, z),
                    "g_population_total": g * n,
                    "gain_vs_random": g - g_rand,
                    "gain_vs_response": float("nan"),  # filled below
                }
            )
        g_resp = policy_g.get("response")
        if g_resp is not None:
            for row in rows:
                if row["budget"] == float(budget) and row["policy"] != "random_analytical":
                    row["gain_vs_response"] = row["g_per_eligible"] - g_resp
    return pd.DataFrame(rows)


def paired_policy_comparisons(
    scores_by_policy: Mapping[str, np.ndarray],
    z: np.ndarray,
    tie_keys: np.ndarray,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    mean_z: Optional[float] = None,
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Paired differences at fixed budgets; random uses analytical contribution k*Z_i mean.

    For random, per-observation contribution to G is budget * Z_i (same for every unit
    in expectation under uniform random; for the analytical baseline we use budget*Z_i
    as the mean-equivalent contribution vector for paired contrasts vs ranked policies).
    """
    if mean_z is None:
        mean_z = float(np.mean(z))
    if pairs is None:
        pairs = [
            ("response", "random_analytical"),
            ("t_learner", "random_analytical"),
            ("x_learner", "random_analytical"),
            ("t_learner", "response"),
            ("x_learner", "response"),
            ("x_learner", "t_learner"),
        ]
    rows = []
    for budget in budgets:
        contrib: Dict[str, np.ndarray] = {
            "random_analytical": budget * z,
        }
        for name, scores in scores_by_policy.items():
            mask = selection_mask(scores, budget, tie_keys)
            contrib[name] = mask.astype(np.float64) * z
        for a, b in pairs:
            if a not in contrib or b not in contrib:
                continue
            ci = paired_difference_ci(contrib[a], contrib[b])
            rows.append(
                {
                    "budget": float(budget),
                    "contrast": f"{a}_minus_{b}",
                    "policy_a": a,
                    "policy_b": b,
                    **ci,
                }
            )
    return pd.DataFrame(rows)


def make_synthetic_randomized_experiment(
    n: int = 4000,
    e: float = 0.5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic RCT with known linear CATE for correctness tests.

    Returns X, t, y, true_cate, true_ate.
    """
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    X = np.column_stack([x0, x1] + [rng.normal(size=n) for _ in range(10)])
    true_cate = 0.2 * x0  # mean ~0, heterogeneous
    true_ate = float(true_cate.mean())
    t = (rng.random(n) < e).astype(np.int64)
    base = 1.0 / (1.0 + np.exp(-(0.1 * x0)))
    p = np.clip(base + t * true_cate, 1e-6, 1 - 1e-6)
    y = (rng.random(n) < p).astype(np.int64)
    return X, t, y, true_cate, np.array([true_ate])


# ---------------------------------------------------------------------------
# Stage B.1: base-learner families (linear vs LightGBM)
# ---------------------------------------------------------------------------

ClassifierFactory = Callable[[], Any]
RegressorFactory = Callable[[], Any]


def make_logistic_classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=1000, solver="lbfgs")


def make_ridge_regressor() -> Ridge:
    return Ridge(alpha=1.0)


def make_lgbm_classifier() -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(objective="binary", **LGBM_FIXED_PARAMS)


def make_lgbm_regressor() -> Any:
    from lightgbm import LGBMRegressor

    return LGBMRegressor(objective="regression", **LGBM_FIXED_PARAMS)


def positive_class_proba(model: Any, X: Any) -> np.ndarray:
    """Extract P(Y=1 | X) from a binary classifier's predict_proba output."""
    proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError(f"Expected binary predict_proba with >=2 columns; got shape {proba.shape}")
    classes = getattr(model, "classes_", None)
    if classes is None:
        return proba[:, 1]
    classes = np.asarray(classes)
    pos_idx = np.where(classes == 1)[0]
    if len(pos_idx) != 1:
        raise ValueError(f"Could not locate positive class 1 in classes_={classes!r}")
    out = proba[:, int(pos_idx[0])]
    if not np.all(np.isfinite(out)):
        raise RuntimeError("Non-finite positive-class probabilities")
    return out


def normalized_policy_value(mask: np.ndarray, treatment: np.ndarray, outcome: np.ndarray, budget: float) -> float:
    """G_normalized(π_k) = k * (mean(Y|T=1,selected) - mean(Y|T=0,selected))."""
    sel = mask.astype(bool)
    t = treatment[sel].astype(np.int64)
    y = outcome[sel].astype(np.int64)
    n_t = int((t == 1).sum())
    n_c = int((t == 0).sum())
    if n_t == 0 or n_c == 0:
        return float("nan")
    dim = float(y[t == 1].mean() - y[t == 0].mean())
    return float(budget * dim)


def normalized_random_baseline(treatment: np.ndarray, outcome: np.ndarray, budget: float) -> float:
    """G_normalized_random(k) = k * DIM_full_holdout."""
    t = treatment.astype(np.int64)
    y = outcome.astype(np.int64)
    n_t = int((t == 1).sum())
    n_c = int((t == 0).sum())
    if n_t == 0 or n_c == 0:
        return float("nan")
    dim = float(y[t == 1].mean() - y[t == 0].mean())
    return float(budget * dim)


def incrementality_capture(g_at_k: float, g_at_1: float) -> float:
    """C(k) = G(k) / G(1). Caller must decide whether the denominator is meaningful."""
    if not np.isfinite(g_at_1) or g_at_1 == 0.0:
        return float("nan")
    return float(g_at_k / g_at_1)


def targeting_overlap(
    masks: Mapping[str, np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise Jaccard and shared-selected-fraction among equal-size selection masks.

    Returns (jaccard_df, shared_fraction_df) with policies as rows/columns.
    Shared fraction is |A ∩ B| / |A| (asymmetric in principle; equal |A|=|B| ⇒ symmetric).
    """
    names = list(masks.keys())
    n = len(names)
    jaccard = np.zeros((n, n), dtype=np.float64)
    shared = np.zeros((n, n), dtype=np.float64)
    bool_masks = {k: np.asarray(v, dtype=bool) for k, v in masks.items()}
    sizes = {k: int(m.sum()) for k, m in bool_masks.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"Selection sizes must be equal for overlap; got {sizes}")
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            inter = int(np.logical_and(bool_masks[a], bool_masks[b]).sum())
            union = int(np.logical_or(bool_masks[a], bool_masks[b]).sum())
            jaccard[i, j] = float(inter / union) if union else float("nan")
            shared[i, j] = float(inter / sizes[a]) if sizes[a] else float("nan")
    j_df = pd.DataFrame(jaccard, index=names, columns=names)
    s_df = pd.DataFrame(shared, index=names, columns=names)
    return j_df, s_df


def _model_frame(X: np.ndarray) -> pd.DataFrame:
    """Named feature frame so LightGBM fit/predict share consistent column names."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(FEATURE_COLS):
        raise ValueError(f"Expected X with {len(FEATURE_COLS)} columns; got shape {getattr(X, 'shape', None)}")
    return pd.DataFrame(X, columns=FEATURE_COLS)


@dataclass
class FittedTLearnerFamily:
    """T-Learner with pluggable binary classifiers (logistic or LightGBM)."""

    make_classifier: ClassifierFactory
    family: str = "custom"
    m1: Any = field(default=None, repr=False)
    m0: Any = field(default=None, repr=False)
    fitted_: bool = False
    fit_notes_: Dict[str, Any] = field(default_factory=dict)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> "FittedTLearnerFamily":
        t = t.astype(np.int64)
        y = y.astype(np.int64)
        Xf = _model_frame(X)
        self.m1 = self.make_classifier()
        self.m0 = self.make_classifier()
        self.m1.fit(Xf.iloc[t == 1], y[t == 1])
        self.m0.fit(Xf.iloc[t == 0], y[t == 0])
        self.fitted_ = True
        self.fit_notes_ = {
            "family": self.family,
            "n_treat": int((t == 1).sum()),
            "n_control": int((t == 0).sum()),
            "m1": _model_fit_notes(self.m1),
            "m0": _model_fit_notes(self.m0),
        }
        return self

    def predict_mu1(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("T-Learner is not fitted")
        return positive_class_proba(self.m1, _model_frame(X))

    def predict_mu0(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("T-Learner is not fitted")
        return positive_class_proba(self.m0, _model_frame(X))

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        return self.predict_mu1(X) - self.predict_mu0(X)


@dataclass
class FittedXLearnerFamily:
    """X-Learner with pluggable classifiers (stage-1) and regressors (stage-2).

    Canonical blend: τ(x) = e τ0(x) + (1-e) τ1(x).
    Changing both stages across families prevents attributing gains to either stage alone.
    """

    make_classifier: ClassifierFactory
    make_regressor: RegressorFactory
    family: str = "custom"
    e: float = BENCHMARK_E
    m1: Any = field(default=None, repr=False)
    m0: Any = field(default=None, repr=False)
    tau1: Any = field(default=None, repr=False)
    tau0: Any = field(default=None, repr=False)
    fitted_: bool = False
    reused_t_models_: bool = False
    fit_notes_: Dict[str, Any] = field(default_factory=dict)

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        y: np.ndarray,
        t_learner: Optional[FittedTLearnerFamily] = None,
    ) -> "FittedXLearnerFamily":
        t = t.astype(np.int64)
        y = y.astype(np.int64)
        Xf = _model_frame(X)
        if t_learner is not None:
            if not t_learner.fitted_:
                raise RuntimeError("Provided T-Learner is not fitted")
            self.m1 = t_learner.m1
            self.m0 = t_learner.m0
            self.reused_t_models_ = True
        else:
            self.m1 = self.make_classifier()
            self.m0 = self.make_classifier()
            self.m1.fit(Xf.iloc[t == 1], y[t == 1])
            self.m0.fit(Xf.iloc[t == 0], y[t == 0])
            self.reused_t_models_ = False

        d1 = y[t == 1] - positive_class_proba(self.m0, Xf.iloc[t == 1])
        d0 = positive_class_proba(self.m1, Xf.iloc[t == 0]) - y[t == 0]
        self.tau1 = self.make_regressor()
        self.tau0 = self.make_regressor()
        self.tau1.fit(Xf.iloc[t == 1], d1)
        self.tau0.fit(Xf.iloc[t == 0], d0)
        self.fitted_ = True
        self.fit_notes_ = {
            "family": self.family,
            "e": self.e,
            "reused_t_models": self.reused_t_models_,
            "d1_mean": float(np.mean(d1)),
            "d0_mean": float(np.mean(d0)),
            "tau1": _model_fit_notes(self.tau1),
            "tau0": _model_fit_notes(self.tau0),
        }
        return self

    def predict_tau1(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("X-Learner is not fitted")
        out = np.asarray(self.tau1.predict(_model_frame(X)), dtype=np.float64)
        if not np.all(np.isfinite(out)):
            raise RuntimeError("Non-finite tau1 predictions")
        return out

    def predict_tau0(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("X-Learner is not fitted")
        out = np.asarray(self.tau0.predict(_model_frame(X)), dtype=np.float64)
        if not np.all(np.isfinite(out)):
            raise RuntimeError("Non-finite tau0 predictions")
        return out

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("X-Learner is not fitted")
        return x_learner_blend(self.predict_tau0(X), self.predict_tau1(X), e=self.e)


def _model_fit_notes(model: Any) -> Dict[str, Any]:
    notes: Dict[str, Any] = {"type": type(model).__name__}
    if hasattr(model, "get_params"):
        try:
            raw = model.get_params()
            notes["params"] = {
                k: (repr(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
                for k, v in raw.items()
            }
        except Exception as exc:  # pragma: no cover
            notes["params_error"] = str(exc)
    # LightGBM booster tree count when available
    booster = getattr(model, "booster_", None)
    if booster is not None:
        try:
            notes["num_trees"] = int(booster.num_trees())
        except Exception:  # pragma: no cover
            pass
    n_est = getattr(model, "n_estimators", None)
    if n_est is not None:
        notes["n_estimators"] = int(n_est)
    best_iter = getattr(model, "best_iteration_", None)
    if best_iter is not None:
        notes["best_iteration"] = int(best_iter) if best_iter else None
    return notes


def fit_family_scores(
    X_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    family: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Fit response / T / X for one base-learner family; return test scores + fit notes."""
    if family == "linear":
        t_model = FittedTLearnerFamily(
            make_classifier=make_logistic_classifier, family="linear"
        ).fit(X_train, t_train, y_train)
        x_model = FittedXLearnerFamily(
            make_classifier=make_logistic_classifier,
            make_regressor=make_ridge_regressor,
            family="linear",
            e=BENCHMARK_E,
        ).fit(X_train, t_train, y_train, t_learner=t_model)
        prefix = {"response": "response_logistic", "t": "t_learner_logistic", "x": "x_learner_linear"}
    elif family == "lgbm":
        t_model = FittedTLearnerFamily(
            make_classifier=make_lgbm_classifier, family="lgbm"
        ).fit(X_train, t_train, y_train)
        x_model = FittedXLearnerFamily(
            make_classifier=make_lgbm_classifier,
            make_regressor=make_lgbm_regressor,
            family="lgbm",
            e=BENCHMARK_E,
        ).fit(X_train, t_train, y_train, t_learner=t_model)
        prefix = {"response": "response_lgbm", "t": "t_learner_lgbm", "x": "x_learner_lgbm"}
    else:
        raise ValueError(f"Unknown family: {family}")

    scores = {
        prefix["response"]: t_model.predict_mu1(X_test),
        prefix["t"]: t_model.predict_cate(X_test),
        prefix["x"]: x_model.predict_cate(X_test),
    }
    for name, s in scores.items():
        if not np.all(np.isfinite(s)):
            raise RuntimeError(f"Non-finite scores for policy {name}")
    notes = {
        "family": family,
        "t_learner": t_model.fit_notes_,
        "x_learner": x_model.fit_notes_,
        "response_reuses_t_mu1": True,
        "x_reuses_t_outcome_models": x_model.reused_t_models_,
        "note_x_both_stages_changed": (
            "For LightGBM, both X-Learner stages use nonlinear models; "
            "performance differences vs linear cannot be attributed to either stage alone."
        ),
    }
    return scores, notes


STAGE_B1_PAIRED_CONTRASTS: Tuple[Tuple[str, str], ...] = (
    # Model family comparisons
    ("response_lgbm", "response_logistic"),
    ("t_learner_lgbm", "t_learner_logistic"),
    ("x_learner_lgbm", "x_learner_linear"),
    # Strategy comparisons within LightGBM
    ("t_learner_lgbm", "response_lgbm"),
    ("x_learner_lgbm", "response_lgbm"),
    ("x_learner_lgbm", "t_learner_lgbm"),
    # Baseline vs random
    ("response_logistic", "random_analytical"),
    ("t_learner_logistic", "random_analytical"),
    ("x_learner_linear", "random_analytical"),
    ("response_lgbm", "random_analytical"),
    ("t_learner_lgbm", "random_analytical"),
    ("x_learner_lgbm", "random_analytical"),
    # Within-linear family (Stage B completeness)
    ("t_learner_logistic", "response_logistic"),
    ("x_learner_linear", "response_logistic"),
    ("x_learner_linear", "t_learner_logistic"),
)
