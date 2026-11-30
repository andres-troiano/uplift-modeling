"""Holdout uplift targeting evaluation (Stage B).

Train/test protocol, corrected T-/X-Learners, IPW policy value, and paired CIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
) -> pd.DataFrame:
    """Paired differences at fixed budgets; random uses analytical contribution k*Z_i mean.

    For random, per-observation contribution to G is budget * Z_i (same for every unit
    in expectation under uniform random; for the analytical baseline we use budget*Z_i
    as the mean-equivalent contribution vector for paired contrasts vs ranked policies).
    """
    if mean_z is None:
        mean_z = float(np.mean(z))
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
