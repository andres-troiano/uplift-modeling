#!/usr/bin/env python3
"""Stage B propensity sensitivity check (does not overwrite primary holdout artifacts).

Reproduces frozen split + logistic/Ridge scores, then compares:
  - Horvitz–Thompson G with constant e=0.85 (primary Stage B metric)
  - Normalized G = k * (DIM within selected set)
against analytical random baselines under each definition.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.estimation.holdout import (
    BENCHMARK_E,
    DEFAULT_BUDGETS,
    DEFAULT_SEED,
    DEFAULT_TEST_N,
    DEFAULT_TRAIN_N,
    FEATURE_COLS,
    FittedTLearner,
    FittedXLearner,
    analytical_random_value,
    decile_diagnostics,
    ipw_pseudo_outcome,
    make_disjoint_split,
    policy_value,
    ranking_order,
    selection_mask,
)

PARQUET_PATH = REPO_ROOT / "data" / "official" / "criteo-uplift-v2.1.official.parquet"
OUT_DIR = REPO_ROOT / "reports" / "holdout_v1" / "sensitivity"
PRIMARY_DIR = REPO_ROOT / "reports" / "holdout_v1"
EXPECTED_ROWS = 13_979_592
OUTCOMES = ("conversion", "visit")
SCORED_POLICIES = ("response", "t_learner", "x_learner")


def _json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")


def selected_arm_stats(
    mask: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    e_design: float = BENCHMARK_E,
) -> Dict[str, float]:
    sel = mask.astype(bool)
    n_sel = int(sel.sum())
    t_s = t[sel].astype(np.int64)
    y_s = y[sel].astype(np.int64)
    n_t = int((t_s == 1).sum())
    n_c = int((t_s == 0).sum())
    y_t = int(y_s[t_s == 1].sum()) if n_t else 0
    y_c = int(y_s[t_s == 0].sum()) if n_c else 0
    e_emp = float(n_t / n_sel) if n_sel else float("nan")
    p_t = float(y_t / n_t) if n_t else float("nan")
    p_c = float(y_c / n_c) if n_c else float("nan")
    dim = p_t - p_c if (n_t and n_c) else float("nan")
    mean_z = float(y_t / (e_design * n_sel) - y_c / ((1.0 - e_design) * n_sel)) if n_sel else float("nan")
    se_e = float(np.sqrt(e_design * (1.0 - e_design) / n_sel)) if n_sel else float("nan")
    z_vs_design = float((e_emp - e_design) / se_e) if n_sel and se_e > 0 else float("nan")
    return {
        "n_selected": float(n_sel),
        "n_treat": float(n_t),
        "n_control": float(n_c),
        "outcome_count_treat": float(y_t),
        "outcome_count_control": float(y_c),
        "e_emp": e_emp,
        "e_design": float(e_design),
        "e_emp_minus_design": float(e_emp - e_design) if np.isfinite(e_emp) else float("nan"),
        "z_vs_bernoulli_e_design": z_vs_design,
        "rate_treat": p_t,
        "rate_control": p_c,
        "dim": dim,
        "mean_ipw_z_e_design": mean_z,
    }


def reproduce_scores(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    outcome: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    X_train = df.iloc[train_idx][FEATURE_COLS].to_numpy(dtype=np.float64)
    t_train = df.iloc[train_idx]["treatment"].to_numpy(dtype=np.int64)
    y_train = df.iloc[train_idx][outcome].to_numpy(dtype=np.int64)
    X_test = df.iloc[test_idx][FEATURE_COLS].to_numpy(dtype=np.float64)
    t_test = df.iloc[test_idx]["treatment"].to_numpy(dtype=np.int64)
    y_test = df.iloc[test_idx][outcome].to_numpy(dtype=np.int64)

    t_learner = FittedTLearner().fit(X_train, t_train, y_train)
    x_learner = FittedXLearner(e=BENCHMARK_E).fit(X_train, t_train, y_train, t_learner=t_learner)
    scores = {
        "response": t_learner.predict_mu1(X_test),
        "t_learner": t_learner.predict_cate(X_test),
        "x_learner": x_learner.predict_cate(X_test),
    }
    return scores, t_test, y_test


def verify_against_primary(outcome: str, scores: Mapping[str, np.ndarray], t: np.ndarray, y: np.ndarray, tie_keys: np.ndarray) -> None:
    """Sanity: reproduced HT G@20% must match primary artifact within tight tolerance."""
    primary = pd.read_csv(PRIMARY_DIR / outcome / "policy_values_by_budget.csv")
    z = ipw_pseudo_outcome(t, y, e=BENCHMARK_E)
    for policy in SCORED_POLICIES:
        mask = selection_mask(scores[policy], 0.2, tie_keys)
        g = policy_value(mask, z)
        ref = float(
            primary[(primary["policy"] == policy) & np.isclose(primary["budget"], 0.2)][
                "g_per_eligible"
            ].iloc[0]
        )
        if abs(g - ref) > 1e-12:
            raise RuntimeError(
                f"Reproduced scores diverge from primary artifact for {outcome}/{policy}: "
                f"got {g!r} vs {ref!r}"
            )


def run_outcome(
    outcome: str,
    scores: Mapping[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    tie_keys: np.ndarray,
) -> Dict[str, Any]:
    n = len(t)
    z = ipw_pseudo_outcome(t, y, e=BENCHMARK_E)
    mean_z = float(z.mean())
    # Full-test DIM for normalized random baseline
    n_t = int((t == 1).sum())
    n_c = int((t == 0).sum())
    p_t = float(y[t == 1].mean())
    p_c = float(y[t == 0].mean())
    dim_full = p_t - p_c

    balance_rows: List[Dict[str, Any]] = []
    value_rows: List[Dict[str, Any]] = []

    for budget in DEFAULT_BUDGETS:
        n_sel = int(np.floor(budget * n + 1e-12))
        g_ht_rand = analytical_random_value(mean_z, budget)
        g_norm_rand = float(budget * dim_full)

        value_rows.append(
            {
                "outcome": outcome,
                "policy": "random_analytical",
                "budget": float(budget),
                "n_selected": n_sel,
                "g_ht_e085": g_ht_rand,
                "g_normalized_k_dim": g_norm_rand,
                "gain_ht_vs_random": 0.0,
                "gain_norm_vs_random": 0.0,
                "gain_ht_vs_response": float("nan"),
                "gain_norm_vs_response": float("nan"),
                "rank_ht": 0,
                "rank_norm": 0,
            }
        )

        policy_stats: Dict[str, Dict[str, float]] = {}
        for policy in SCORED_POLICIES:
            mask = selection_mask(scores[policy], budget, tie_keys)
            st = selected_arm_stats(mask, t, y)
            policy_stats[policy] = st
            g_ht = policy_value(mask, z)
            g_norm = float(budget * st["dim"]) if np.isfinite(st["dim"]) else float("nan")
            balance_rows.append(
                {
                    "outcome": outcome,
                    "policy": policy,
                    "budget": float(budget),
                    **st,
                    "g_ht_e085": g_ht,
                    "g_normalized_k_dim": g_norm,
                }
            )
            value_rows.append(
                {
                    "outcome": outcome,
                    "policy": policy,
                    "budget": float(budget),
                    "n_selected": int(st["n_selected"]),
                    "g_ht_e085": g_ht,
                    "g_normalized_k_dim": g_norm,
                    "gain_ht_vs_random": g_ht - g_ht_rand,
                    "gain_norm_vs_random": g_norm - g_norm_rand,
                    "gain_ht_vs_response": float("nan"),
                    "gain_norm_vs_response": float("nan"),
                }
            )

        # Fill vs-response gains and ranks within budget
        g_ht_resp = next(r["g_ht_e085"] for r in value_rows if r["budget"] == float(budget) and r["policy"] == "response")
        g_norm_resp = next(
            r["g_normalized_k_dim"] for r in value_rows if r["budget"] == float(budget) and r["policy"] == "response"
        )
        scored_rows = [r for r in value_rows if r["budget"] == float(budget) and r["policy"] in SCORED_POLICIES]
        for r in scored_rows:
            r["gain_ht_vs_response"] = r["g_ht_e085"] - g_ht_resp
            r["gain_norm_vs_response"] = r["g_normalized_k_dim"] - g_norm_resp
        # ranks: 1 = best among scored + we also rank random separately; rank scored policies only
        order_ht = sorted(scored_rows, key=lambda r: -r["g_ht_e085"])
        order_norm = sorted(scored_rows, key=lambda r: -r["g_normalized_k_dim"])
        for i, r in enumerate(order_ht, start=1):
            r["rank_ht"] = i
        for i, r in enumerate(order_norm, start=1):
            r["rank_norm"] = i

    # Decile treatment prevalence for uplift learners
    decile_rows: List[Dict[str, Any]] = []
    for policy in ("t_learner", "x_learner"):
        dec = decile_diagnostics(scores[policy], t, y, tie_keys)
        for _, row in dec.iterrows():
            n_d = int(row["n"])
            n_t = int(row["n_treat"])
            e_emp = n_t / n_d if n_d else float("nan")
            se_e = float(np.sqrt(BENCHMARK_E * (1 - BENCHMARK_E) / n_d)) if n_d else float("nan")
            decile_rows.append(
                {
                    "outcome": outcome,
                    "policy": policy,
                    "decile": int(row["decile"]),
                    "n": n_d,
                    "n_treat": n_t,
                    "n_control": int(row["n_control"]),
                    "e_emp": e_emp,
                    "e_emp_minus_design": e_emp - BENCHMARK_E,
                    "z_vs_bernoulli_e_design": (e_emp - BENCHMARK_E) / se_e if se_e else float("nan"),
                    "observed_ate_dim": float(row["observed_ate"]),
                    "mean_predicted_cate": float(row["mean_predicted_cate"]),
                }
            )

    # Ranking change summary at each budget
    rank_changes = []
    for budget in DEFAULT_BUDGETS:
        rows = [r for r in value_rows if r["budget"] == float(budget) and r["policy"] in SCORED_POLICIES]
        ht_order = [r["policy"] for r in sorted(rows, key=lambda x: x["rank_ht"])]
        norm_order = [r["policy"] for r in sorted(rows, key=lambda x: x["rank_norm"])]
        rank_changes.append(
            {
                "outcome": outcome,
                "budget": float(budget),
                "order_ht": ht_order,
                "order_normalized": norm_order,
                "ranking_changed": ht_order != norm_order,
                "best_ht": ht_order[0],
                "best_normalized": norm_order[0],
            }
        )

    return {
        "balance": balance_rows,
        "values": value_rows,
        "deciles": decile_rows,
        "rank_changes": rank_changes,
        "full_test": {
            "outcome": outcome,
            "n": n,
            "n_treat": n_t,
            "n_control": n_c,
            "e_emp": float(n_t / n),
            "dim": dim_full,
            "mean_ipw_z_e085": mean_z,
            "rate_treat": p_t,
            "rate_control": p_c,
        },
    }


def main() -> int:
    print("=== Stage B propensity sensitivity (non-destructive) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cols = FEATURE_COLS + ["treatment", "conversion", "visit"]
    table = pq.read_table(PARQUET_PATH, columns=cols)
    if table.num_rows != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} rows; got {table.num_rows}")
    df = table.to_pandas()
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
    for c in ("treatment", "conversion", "visit"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.int8)

    train_idx, test_idx = make_disjoint_split(
        len(df), train_n=DEFAULT_TRAIN_N, test_n=DEFAULT_TEST_N, seed=DEFAULT_SEED
    )
    tie_keys = test_idx.astype(np.int64)

    all_balance: List[Dict[str, Any]] = []
    all_values: List[Dict[str, Any]] = []
    all_deciles: List[Dict[str, Any]] = []
    all_rank: List[Dict[str, Any]] = []
    full_tests: Dict[str, Any] = {}

    for outcome in OUTCOMES:
        print(f"Reproducing scores for {outcome} ...")
        scores, t_test, y_test = reproduce_scores(df, train_idx, test_idx, outcome)
        verify_against_primary(outcome, scores, t_test, y_test, tie_keys)
        print(f"  matched primary HT@20%")
        out = run_outcome(outcome, scores, t_test, y_test, tie_keys)
        all_balance.extend(out["balance"])
        all_values.extend(out["values"])
        all_deciles.extend(out["deciles"])
        all_rank.extend(out["rank_changes"])
        full_tests[outcome] = out["full_test"]

    bal_df = pd.DataFrame(all_balance)
    val_df = pd.DataFrame(all_values)
    dec_df = pd.DataFrame(all_deciles)
    rank_df = pd.DataFrame(all_rank)

    bal_df.to_csv(OUT_DIR / "treatment_balance_by_policy_budget.csv", index=False)
    val_df.to_csv(OUT_DIR / "policy_value_ht_vs_normalized.csv", index=False)
    dec_df.to_csv(OUT_DIR / "treatment_prevalence_by_decile.csv", index=False)
    rank_df.to_csv(OUT_DIR / "ranking_sensitivity.csv", index=False)

    # Compact headline table @ 10/20/30
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Descriptive sensitivity only. Normalized estimator uses k * DIM_selected; "
            "does not include paired CIs. Primary Stage B artifacts untouched."
        ),
        "design_propensity": BENCHMARK_E,
        "full_test": full_tests,
        "ranking_changes": rank_df.to_dict(orient="records"),
        "max_abs_z_vs_design": float(bal_df["z_vs_bernoulli_e_design"].abs().max()),
        "max_e_emp": float(bal_df["e_emp"].max()),
        "min_e_emp": float(bal_df["e_emp"].min()),
    }
    _json_dump(OUT_DIR / "sensitivity_summary.json", summary)

    print("\n=== Ranking sensitivity ===")
    print(rank_df.to_string(index=False))
    print("\n=== Max treatment imbalance among selected sets ===")
    worst = bal_df.loc[bal_df["z_vs_bernoulli_e_design"].abs().idxmax()]
    print(
        f"{worst['outcome']}/{worst['policy']}@{worst['budget']}: "
        f"e_emp={worst['e_emp']:.6f} z={worst['z_vs_bernoulli_e_design']:.2f}"
    )
    print(f"\nArtifacts under {OUT_DIR} (primary holdout_v1 files unchanged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
