#!/usr/bin/env python3
"""Stage B.1: nonlinear base-learner holdout benchmark (LightGBM vs linear).

Reconstructs the original Stage B 500k training set, samples a new 2M holdout
(seed 43) disjoint from Stage B train/test, evaluates seven policies under the
same IPW protocol, and writes aggregates under reports/holdout_nonlinear_v1/.

Does not modify Stage A/B artifacts or the official dataset. Does not alter
scripts/stage_b_holdout_benchmark.py behavior.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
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
    FORBIDDEN_FEATURE_COLS,
    LGBM_FIXED_PARAMS,
    STAGE_B1_HOLDOUT_SEED,
    STAGE_B1_PAIRED_CONTRASTS,
    analytical_random_value,
    area_vs_random,
    assert_feature_cols,
    cumulative_policy_curve,
    decile_diagnostics,
    evaluate_policies_at_budgets,
    fit_family_scores,
    incrementality_capture,
    ipw_pseudo_outcome,
    make_disjoint_split,
    make_stage_b1_splits,
    normalized_policy_value,
    normalized_random_baseline,
    paired_policy_comparisons,
    policy_value,
    selection_mask,
    summarize_arm,
    targeting_overlap,
)

PARQUET_PATH = REPO_ROOT / "data" / "official" / "criteo-uplift-v2.1.official.parquet"
OUT_DIR = REPO_ROOT / "reports" / "holdout_nonlinear_v1"
EXPECTED_ROWS = 13_979_592
OUTCOMES = ("conversion", "visit")

SCORED_POLICIES = (
    "response_logistic",
    "t_learner_logistic",
    "x_learner_linear",
    "response_lgbm",
    "t_learner_lgbm",
    "x_learner_lgbm",
)

POLICY_LABELS = {
    "random_analytical": "Random",
    "response_logistic": "Response — Logistic",
    "t_learner_logistic": "T-Learner — Logistic",
    "x_learner_linear": "X-Learner — Linear",
    "response_lgbm": "Response — LightGBM",
    "t_learner_lgbm": "T-Learner — LightGBM",
    "x_learner_lgbm": "X-Learner — LightGBM",
}

# Strategy colors; line styles distinguish model families
POLICY_COLORS = {
    "random_analytical": "#6b7280",
    "response_logistic": "#2563eb",
    "response_lgbm": "#2563eb",
    "t_learner_logistic": "#d97706",
    "t_learner_lgbm": "#d97706",
    "x_learner_linear": "#059669",
    "x_learner_lgbm": "#059669",
}
POLICY_LINESTYLES = {
    "random_analytical": "-",
    "response_logistic": "--",
    "t_learner_logistic": "--",
    "x_learner_linear": "--",
    "response_lgbm": "-",
    "t_learner_lgbm": "-",
    "x_learner_lgbm": "-",
}


def _json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")


def load_population(path: Path) -> Tuple[pd.DataFrame, int]:
    if not path.exists():
        raise FileNotFoundError(f"Missing official parquet: {path}")
    cols = FEATURE_COLS + ["treatment", "conversion", "visit", "exposure"]
    table = pq.read_table(path, columns=cols)
    n = table.num_rows
    if n != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS:,} rows; got {n:,}")
    df = table.to_pandas()
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
    for c in ("treatment", "conversion", "visit", "exposure"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.int8)
    return df, n


def matrix_xy(
    df: pd.DataFrame,
    idx: np.ndarray,
    outcome: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert_feature_cols(FEATURE_COLS)
    sub = df.iloc[idx]
    X = sub[FEATURE_COLS].to_numpy(dtype=np.float64, copy=True)
    t = sub["treatment"].to_numpy(dtype=np.int64, copy=True)
    y = sub[outcome].to_numpy(dtype=np.int64, copy=True)
    if X.shape[1] != 12:
        raise RuntimeError("Feature matrix must have 12 columns")
    return X, t, y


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
    se_e = float(np.sqrt(e_design * (1.0 - e_design) / n_sel)) if n_sel else float("nan")
    z_vs = float((e_emp - e_design) / se_e) if n_sel and se_e > 0 else float("nan")
    return {
        "n_selected": float(n_sel),
        "n_treat": float(n_t),
        "n_control": float(n_c),
        "outcome_count_treat": float(y_t),
        "outcome_count_control": float(y_c),
        "e_emp": e_emp,
        "e_design": float(e_design),
        "e_emp_minus_design": float(e_emp - e_design) if np.isfinite(e_emp) else float("nan"),
        "z_vs_bernoulli_e_design": z_vs,
        "rate_treat": p_t,
        "rate_control": p_c,
        "dim": dim,
    }


def plot_cumulative(
    curves: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    mean_z: float,
    outcome: str,
    out_path: Path,
    policies: Optional[Sequence[str]] = None,
    title_suffix: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fracs = np.linspace(0, 1, 101)
    ax.plot(
        fracs,
        fracs * mean_z,
        color=POLICY_COLORS["random_analytical"],
        lw=2,
        ls=POLICY_LINESTYLES["random_analytical"],
        label=POLICY_LABELS["random_analytical"],
    )
    order = list(policies) if policies is not None else list(SCORED_POLICIES)
    for name in order:
        x, y = curves[name]
        ax.plot(
            x,
            y,
            color=POLICY_COLORS[name],
            lw=2,
            ls=POLICY_LINESTYLES[name],
            label=POLICY_LABELS[name],
        )
    ax.set_xlabel("Targeting budget fraction")
    ax.set_ylabel(f"Incremental {outcome}s per eligible user (HT IPW, e=0.85)")
    title = f"{outcome.title()}: cumulative incremental value (HT)"
    if title_suffix:
        title = f"{title} — {title_suffix}"
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_capture(
    capture_df: pd.DataFrame,
    outcome: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name in SCORED_POLICIES:
        sub = capture_df[capture_df["policy"] == name].sort_values("budget")
        if sub.empty or not np.isfinite(sub["capture"].to_numpy()).any():
            continue
        ax.plot(
            sub["budget"].to_numpy(),
            sub["capture"].to_numpy(),
            color=POLICY_COLORS[name],
            ls=POLICY_LINESTYLES[name],
            lw=2,
            marker="o",
            markersize=4,
            label=POLICY_LABELS[name],
        )
    ax.plot([0, 1], [0, 1], color="#9ca3af", lw=1, ls=":", label="Proportional (ref)")
    ax.set_xlabel("Targeting budget fraction")
    ax.set_ylabel("Fraction of estimated full-population incrementality C(k)=G(k)/G(1)")
    ax.set_title(f"{outcome.title()}: incrementality capture (HT IPW, e=0.85)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_contrasts_budget20(
    contrasts: pd.DataFrame,
    outcome: str,
    out_path: Path,
    contrast_keys: Sequence[str],
    labels: Mapping[str, str],
    title: str,
) -> None:
    sub = contrasts[np.isclose(contrasts["budget"], 0.20)].copy()
    sub = sub[sub["contrast"].isin(contrast_keys)]
    order_map = {c: i for i, c in enumerate(contrast_keys)}
    sub["order"] = sub["contrast"].map(order_map)
    sub = sub.sort_values("order")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y_pos = np.arange(len(sub))
    est = sub["estimate"].to_numpy()
    lo = sub["ci_low"].to_numpy()
    hi = sub["ci_high"].to_numpy()
    ax.errorbar(
        est,
        y_pos,
        xerr=np.vstack([est - lo, hi - est]),
        fmt="o",
        color="#111827",
        ecolor="#6b7280",
        capsize=3,
    )
    ax.axvline(0.0, color="#9ca3af", lw=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels[c] for c in sub["contrast"]])
    ax.set_xlabel(f"Difference in incremental {outcome}s per eligible user (HT IPW)")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_decile(
    decile_df: pd.DataFrame,
    outcome: str,
    model_name: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = decile_df["decile"].to_numpy()
    y = decile_df["observed_ate"].to_numpy()
    yerr = np.vstack(
        [
            y - decile_df["ci95_low"].to_numpy(),
            decile_df["ci95_high"].to_numpy() - y,
        ]
    )
    ax.errorbar(x, y, yerr=yerr, fmt="-o", color="#111827", ecolor="#9ca3af", capsize=3, label="Observed DIM")
    ax.plot(x, decile_df["mean_predicted_cate"].to_numpy(), "--", color="#2563eb", label="Mean predicted CATE")
    ax.axhline(0.0, color="#9ca3af", lw=1)
    ax.set_xlabel("Predicted uplift decile (10 = highest)")
    ax.set_ylabel(f"Assignment effect on {outcome}")
    ax.set_title(f"{outcome.title()}: held-out effect by {model_name} uplift decile")
    ax.set_xticks(list(range(1, 11)))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_overlap_heatmap(jaccard: pd.DataFrame, outcome: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    mat = jaccard.to_numpy()
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
    labels = [POLICY_LABELS.get(c, c) for c in jaccard.columns]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"{outcome.title()}: Jaccard targeting overlap @ 20% (HT selection masks)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_outcome(
    outcome: str,
    X_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    t_test: np.ndarray,
    y_test: np.ndarray,
    test_row_ids: np.ndarray,
    out_dir: Path,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    warning_records: List[str] = []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scores: Dict[str, np.ndarray] = {}
        fit_notes: Dict[str, Any] = {}
        t_fit0 = time.perf_counter()
        for family in ("linear", "lgbm"):
            fam_scores, notes = fit_family_scores(X_train, t_train, y_train, X_test, family=family)
            scores.update(fam_scores)
            fit_notes[family] = notes
        train_infer_s = time.perf_counter() - t_fit0
        for w in caught:
            msg = f"{w.category.__name__}: {w.message}"
            if msg not in warning_records:
                warning_records.append(msg)

    z = ipw_pseudo_outcome(t_test, y_test, e=BENCHMARK_E)
    mean_z = float(z.mean())
    tie_keys = test_row_ids.astype(np.int64)

    t_eval0 = time.perf_counter()
    policy_table = evaluate_policies_at_budgets(
        scores, z, tie_keys, budgets=DEFAULT_BUDGETS, mean_z=mean_z
    )
    # gain_vs_response in evaluate_policies looks for key "response"; leave NaN and add family-specific cols
    contrasts = paired_policy_comparisons(
        scores,
        z,
        tie_keys,
        budgets=DEFAULT_BUDGETS,
        mean_z=mean_z,
        pairs=STAGE_B1_PAIRED_CONTRASTS,
    )

    # Curves + area
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    area_rows = []
    grid = np.linspace(0.0, 1.0, 101)
    g_at_1: Dict[str, float] = {}
    for name, s in scores.items():
        fr, vals = cumulative_policy_curve(s, z, tie_keys, grid=grid)
        curves[name] = (fr, vals)
        if abs(vals[0]) > 1e-12 or abs(vals[-1] - mean_z) > 1e-9:
            raise RuntimeError(f"Curve endpoints invalid for {name}: start={vals[0]} end={vals[-1]} mean_z={mean_z}")
        g_at_1[name] = float(vals[-1])
        area_rows.append(
            {
                "policy": name,
                "area_between_curve_and_random": area_vs_random(fr, vals, mean_z),
                "mean_ipw_pseudo_outcome": mean_z,
            }
        )
    area_rows.append(
        {
            "policy": "random_analytical",
            "area_between_curve_and_random": 0.0,
            "mean_ipw_pseudo_outcome": mean_z,
        }
    )
    area_df = pd.DataFrame(area_rows)

    # Incrementality capture at budgets (and dense grid for plot)
    report_capture = abs(mean_z) > 1e-8  # denominator clearly separated from zero
    capture_budget_rows: List[Dict[str, Any]] = []
    capture_curve_rows: List[Dict[str, Any]] = []
    for name, s in scores.items():
        fr, vals = curves[name]
        for budget in list(DEFAULT_BUDGETS) + [1.0]:
            if budget < 1.0 - 1e-15:
                g_k = policy_value(selection_mask(s, budget, tie_keys), z)
            else:
                g_k = mean_z
            c = incrementality_capture(g_k, mean_z) if report_capture else float("nan")
            capture_budget_rows.append(
                {
                    "policy": name,
                    "budget": float(budget),
                    "g_per_eligible": g_k,
                    "g_at_1": mean_z,
                    "capture": c,
                    "denominator_usable": report_capture,
                }
            )
        for f, v in zip(fr, vals):
            capture_curve_rows.append(
                {
                    "policy": name,
                    "budget": float(f),
                    "g_per_eligible": float(v),
                    "g_at_1": mean_z,
                    "capture": incrementality_capture(float(v), mean_z) if report_capture else float("nan"),
                    "denominator_usable": report_capture,
                }
            )
    capture_budget_df = pd.DataFrame(capture_budget_rows)
    capture_curve_df = pd.DataFrame(capture_curve_rows)

    # Deciles for all four uplift learners
    uplift_policies = {
        "t_learner_logistic": "T-Learner Logistic",
        "x_learner_linear": "X-Learner Linear",
        "t_learner_lgbm": "T-Learner LightGBM",
        "x_learner_lgbm": "X-Learner LightGBM",
    }
    decile_tables: Dict[str, pd.DataFrame] = {}
    for key, label in uplift_policies.items():
        dec = decile_diagnostics(scores[key], t_test, y_test, tie_keys)
        # Verify top decile == 10% targeting mask
        mask_10 = selection_mask(scores[key], 0.10, tie_keys)
        order = np.lexsort((tie_keys, -scores[key]))
        n = len(scores[key])
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n)
        decile = np.minimum(10, 10 - (ranks * 10) // n)
        mask_dec10 = decile == 10
        if not np.array_equal(mask_dec10, mask_10):
            raise RuntimeError(f"Decile-10 mask != 10% targeting for {key}")
        decile_tables[key] = dec

    # Overlap at 20%
    masks_20 = {name: selection_mask(scores[name], 0.20, tie_keys) for name in SCORED_POLICIES}
    jaccard, shared = targeting_overlap(masks_20)

    # Propensity sensitivity (normalized)
    sens_rows = []
    dim_full = float(y_test[t_test == 1].mean() - y_test[t_test == 0].mean())
    for budget in DEFAULT_BUDGETS:
        g_ht_rand = analytical_random_value(mean_z, budget)
        g_norm_rand = normalized_random_baseline(t_test, y_test, budget)
        for name in SCORED_POLICIES:
            mask = selection_mask(scores[name], budget, tie_keys)
            st = selected_arm_stats(mask, t_test, y_test)
            g_ht = policy_value(mask, z)
            g_norm = normalized_policy_value(mask, t_test, y_test, budget)
            sens_rows.append(
                {
                    "outcome": outcome,
                    "policy": name,
                    "budget": float(budget),
                    **st,
                    "g_ht_e085": g_ht,
                    "g_normalized_k_dim": g_norm,
                    "g_ht_random": g_ht_rand,
                    "g_normalized_random": g_norm_rand,
                    "gain_ht_vs_random": g_ht - g_ht_rand,
                    "gain_norm_vs_random": g_norm - g_norm_rand,
                }
            )
    sens_df = pd.DataFrame(sens_rows)

    # Ranking sensitivity
    rank_rows = []
    for budget in DEFAULT_BUDGETS:
        sub = sens_df[np.isclose(sens_df["budget"], budget)].copy()
        order_ht = sub.sort_values("g_ht_e085", ascending=False)["policy"].tolist()
        order_norm = sub.sort_values("g_normalized_k_dim", ascending=False)["policy"].tolist()
        rank_rows.append(
            {
                "outcome": outcome,
                "budget": float(budget),
                "order_ht": order_ht,
                "order_normalized": order_norm,
                "ranking_changed": order_ht != order_norm,
                "best_ht": order_ht[0],
                "best_normalized": order_norm[0],
            }
        )

    eval_s = time.perf_counter() - t_eval0

    # Write artifacts
    odir = out_dir / outcome
    odir.mkdir(parents=True, exist_ok=True)
    policy_table.to_csv(odir / "policy_values_by_budget.csv", index=False)
    contrasts.to_csv(odir / "paired_contrasts.csv", index=False)
    area_df.to_csv(odir / "area_vs_random.csv", index=False)
    capture_budget_df.to_csv(odir / "incrementality_capture.csv", index=False)
    capture_curve_df.to_csv(odir / "incrementality_capture_curves.csv", index=False)

    for key, dec in decile_tables.items():
        dec.to_csv(odir / f"deciles_{key}.csv", index=False)
        plot_decile(dec, outcome, uplift_policies[key], odir / f"fig_decile_{key}.png")

    jaccard.to_csv(odir / "targeting_overlap_jaccard_budget20.csv")
    shared.to_csv(odir / "targeting_overlap_shared_fraction_budget20.csv")
    sens_df.to_csv(odir / "propensity_sensitivity.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(odir / "ranking_sensitivity.csv", index=False)

    curve_rows = []
    for name, (fr, vals) in curves.items():
        for f, v in zip(fr, vals):
            curve_rows.append({"policy": name, "budget": float(f), "g_per_eligible": float(v)})
    for f in grid:
        curve_rows.append(
            {
                "policy": "random_analytical",
                "budget": float(f),
                "g_per_eligible": float(analytical_random_value(mean_z, float(f))),
            }
        )
    pd.DataFrame(curve_rows).to_csv(odir / "cumulative_curves.csv", index=False)

    plot_cumulative(curves, mean_z, outcome, odir / "fig_cumulative_incremental.png")
    plot_cumulative(
        curves,
        mean_z,
        outcome,
        odir / "fig_cumulative_incremental_linear.png",
        policies=("response_logistic", "t_learner_logistic", "x_learner_linear"),
        title_suffix="linear family",
    )
    plot_cumulative(
        curves,
        mean_z,
        outcome,
        odir / "fig_cumulative_incremental_lgbm.png",
        policies=("response_lgbm", "t_learner_lgbm", "x_learner_lgbm"),
        title_suffix="LightGBM family",
    )
    plot_capture(capture_curve_df, outcome, odir / "fig_incrementality_capture.png")

    plot_contrasts_budget20(
        contrasts,
        outcome,
        odir / "fig_contrasts_family_budget20.png",
        contrast_keys=(
            "response_lgbm_minus_response_logistic",
            "t_learner_lgbm_minus_t_learner_logistic",
            "x_learner_lgbm_minus_x_learner_linear",
        ),
        labels={
            "response_lgbm_minus_response_logistic": "Response LGBM − Logistic",
            "t_learner_lgbm_minus_t_learner_logistic": "T-Learner LGBM − Logistic",
            "x_learner_lgbm_minus_x_learner_linear": "X-Learner LGBM − Linear",
        },
        title=f"{outcome.title()}: LightGBM vs linear @ 20% (HT, 95% CI)",
    )
    plot_contrasts_budget20(
        contrasts,
        outcome,
        odir / "fig_contrasts_lgbm_strategy_budget20.png",
        contrast_keys=(
            "t_learner_lgbm_minus_response_lgbm",
            "x_learner_lgbm_minus_response_lgbm",
            "x_learner_lgbm_minus_t_learner_lgbm",
            "response_lgbm_minus_random_analytical",
            "t_learner_lgbm_minus_random_analytical",
            "x_learner_lgbm_minus_random_analytical",
        ),
        labels={
            "t_learner_lgbm_minus_response_lgbm": "T-Learner − Response (LGBM)",
            "x_learner_lgbm_minus_response_lgbm": "X-Learner − Response (LGBM)",
            "x_learner_lgbm_minus_t_learner_lgbm": "X-Learner − T-Learner (LGBM)",
            "response_lgbm_minus_random_analytical": "Response LGBM − Random",
            "t_learner_lgbm_minus_random_analytical": "T-Learner LGBM − Random",
            "x_learner_lgbm_minus_random_analytical": "X-Learner LGBM − Random",
        },
        title=f"{outcome.title()}: LightGBM strategy contrasts @ 20% (HT, 95% CI)",
    )
    plot_overlap_heatmap(jaccard, outcome, odir / "fig_targeting_overlap_budget20.png")

    elapsed = time.perf_counter() - t0
    summary = {
        "outcome": outcome,
        "mean_ipw_pseudo_outcome": mean_z,
        "dim_full_holdout": dim_full,
        "test_arm_summary": summarize_arm(t_test, y_test),
        "train_arm_summary": summarize_arm(t_train, y_train),
        "policy_values_budget_20": policy_table[np.isclose(policy_table["budget"], 0.20)].to_dict(
            orient="records"
        ),
        "ranking_sensitivity": rank_rows,
        "fit_notes": fit_notes,
        "warnings": warning_records,
        "runtime_seconds": {
            "total": elapsed,
            "train_and_infer": train_infer_s,
            "evaluation": eval_s,
        },
        "incrementality_capture_denominator_usable": report_capture,
        "estimator": "Horvitz-Thompson IPW with constant e=0.85 (primary); normalized k*DIM descriptive",
    }
    _json_dump(odir / "summary.json", summary)
    return summary


def build_split_summary(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    stage_b_test_idx: np.ndarray,
    new_holdout_idx: np.ndarray,
) -> Dict[str, Any]:
    def _split_stats(idx: np.ndarray, name: str) -> Dict[str, Any]:
        sub = df.iloc[idx]
        return {
            "name": name,
            "n": int(len(idx)),
            "treatment_rate": float(sub["treatment"].mean()),
            "conversion_rate": float(sub["conversion"].mean()),
            "visit_rate": float(sub["visit"].mean()),
            "n_treat": int(sub["treatment"].sum()),
            "n_control": int((sub["treatment"] == 0).sum()),
            "conversion_positives": int(sub["conversion"].sum()),
            "visit_positives": int(sub["visit"].sum()),
            "conversion_positives_treat": int(sub.loc[sub["treatment"] == 1, "conversion"].sum()),
            "conversion_positives_control": int(sub.loc[sub["treatment"] == 0, "conversion"].sum()),
            "visit_positives_treat": int(sub.loc[sub["treatment"] == 1, "visit"].sum()),
            "visit_positives_control": int(sub.loc[sub["treatment"] == 0, "visit"].sum()),
        }

    # Verify reconstruction of Stage B train
    train_ref, test_ref = make_disjoint_split(
        len(df), train_n=DEFAULT_TRAIN_N, test_n=DEFAULT_TEST_N, seed=DEFAULT_SEED
    )
    if not np.array_equal(train_idx, train_ref):
        raise RuntimeError("Stage B training indices were not reconstructed exactly")
    if not np.array_equal(stage_b_test_idx, test_ref):
        raise RuntimeError("Stage B test indices were not reconstructed exactly")

    return {
        "parquet": str(PARQUET_PATH.relative_to(REPO_ROOT)),
        "n_population": int(len(df)),
        "stage_b_seed": DEFAULT_SEED,
        "new_holdout_seed": STAGE_B1_HOLDOUT_SEED,
        "train_n": DEFAULT_TRAIN_N,
        "stage_b_test_n": DEFAULT_TEST_N,
        "new_holdout_n": int(len(new_holdout_idx)),
        "intersections": {
            "train_cap_stage_b_test": int(np.intersect1d(train_idx, stage_b_test_idx).size),
            "train_cap_new_holdout": int(np.intersect1d(train_idx, new_holdout_idx).size),
            "stage_b_test_cap_new_holdout": int(np.intersect1d(stage_b_test_idx, new_holdout_idx).size),
        },
        "sensitivity_provenance": (
            "Stage B propensity sensitivity (reports/holdout_v1/sensitivity/) used only the "
            "original Stage B 2M holdout (seed 42 test). No additional row-level holdout to exclude."
        ),
        "holdout_independence_note": (
            "New holdout is independent of current model fitting and disjoint from the previously "
            "inspected Stage B evaluation sample. It is not claimed as completely untouched by all "
            "historical population-level exploration."
        ),
        "train": _split_stats(train_idx, "train_stage_b_reconstructed"),
        "stage_b_test_excluded": _split_stats(stage_b_test_idx, "stage_b_test_excluded"),
        "new_holdout": _split_stats(new_holdout_idx, "new_holdout_seed43"),
        "feature_cols": FEATURE_COLS,
        "forbidden_excluded": list(FORBIDDEN_FEATURE_COLS),
        "benchmark_e": BENCHMARK_E,
        "budgets": list(DEFAULT_BUDGETS),
        "outcomes": list(OUTCOMES),
    }


def main() -> int:
    print("=== Stage B.1: nonlinear base-learner holdout benchmark ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print(f"Loading {PARQUET_PATH} ...")
    df, n_rows = load_population(PARQUET_PATH)
    print(f"Rows: {n_rows:,}")

    train_idx, stage_b_test_idx, new_holdout_idx = make_stage_b1_splits(n_rows)
    print(
        f"Splits: train={len(train_idx):,} stage_b_test={len(stage_b_test_idx):,} "
        f"new_holdout={len(new_holdout_idx):,}"
    )
    print(
        "Intersections:",
        f"train∩b_test={np.intersect1d(train_idx, stage_b_test_idx).size}",
        f"train∩new={np.intersect1d(train_idx, new_holdout_idx).size}",
        f"b_test∩new={np.intersect1d(stage_b_test_idx, new_holdout_idx).size}",
    )

    split_summary = build_split_summary(df, train_idx, stage_b_test_idx, new_holdout_idx)
    _json_dump(OUT_DIR / "split_summary.json", split_summary)

    # Freeze configuration BEFORE inspecting new holdout outcome metrics
    import lightgbm as lgb

    frozen_config = {
        "frozen_before_new_holdout_metrics": True,
        "protocol": {
            "dataset": str(PARQUET_PATH.relative_to(REPO_ROOT)),
            "n_population": EXPECTED_ROWS,
            "train": "exact Stage B reconstruction via make_disjoint_split(seed=42, n=500000)",
            "excluded_from_new_holdout": [
                "Stage B train (500k, seed 42)",
                "Stage B test (2M, seed 42)",
            ],
            "new_holdout": "2M uniform without replacement, seed=43, from remaining rows",
            "sensitivity_rows_excluded": "none beyond Stage B train/test (sensitivity used Stage B test only)",
            "features": FEATURE_COLS,
            "budgets": list(DEFAULT_BUDGETS),
            "e": BENCHMARK_E,
            "tie_breaking": "np.lexsort((row_index, -scores))",
            "policies": [
                "random_analytical",
                *SCORED_POLICIES,
            ],
            "primary_estimator": "HT IPW with e=0.85",
            "sensitivity_estimator": "normalized k * DIM_selected (descriptive)",
            "uncertainty": (
                "Paired normal CI on mean((π_a-π_b)Z), conditional on fitted models and "
                "realized selection masks; excludes training variability; pointwise; "
                "not multiplicity-adjusted; non-significance ≠ equivalence."
            ),
        },
        "models": {
            "linear": {
                "response": "LogisticRegression mu1",
                "t_learner": "LogisticRegression mu1-mu0",
                "x_learner": "Logistic stage-1 + Ridge(alpha=1) stage-2; tau=e*tau0+(1-e)*tau1",
            },
            "lgbm": {
                "response": "LGBMClassifier mu1",
                "t_learner": "LGBMClassifier mu1-mu0",
                "x_learner": (
                    "LGBMClassifier stage-1 + LGBMRegressor stage-2; "
                    "tau=e*tau0+(1-e)*tau1; both stages nonlinear — no stage ablation"
                ),
                "fixed_params": LGBM_FIXED_PARAMS,
                "classifier_objective": "binary",
                "regressor_objective": "regression (squared error)",
            },
        },
        "lightgbm_version": lgb.__version__,
        "no_hpo": True,
        "no_class_weights": True,
        "no_early_stopping_on_holdout": True,
    }
    _json_dump(OUT_DIR / "run_config.json", frozen_config)
    print("Configuration frozen (written before outcome evaluation).")

    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": __import__("pyarrow").__version__,
        "sklearn": __import__("sklearn").__version__,
        "matplotlib": __import__("matplotlib").__version__,
        "lightgbm": lgb.__version__,
        "reproduction_commands": [
            "uv sync --locked",
            "uv run --locked python -m unittest tests.test_stage_b_correctness tests.test_stage_b1_correctness -v",
            "uv run --locked python scripts/stage_b1_nonlinear_benchmark.py",
        ],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_dump(OUT_DIR / "environment.json", env_info)
    _json_dump(
        OUT_DIR / "model_configurations.json",
        {
            "lgbm_fixed_params": LGBM_FIXED_PARAMS,
            "lgbm_version": lgb.__version__,
            "linear_classifier": "LogisticRegression(max_iter=1000, solver='lbfgs')",
            "linear_regressor": "Ridge(alpha=1.0)",
            "x_blend": "tau = e * tau0 + (1 - e) * tau1",
            "e": BENCHMARK_E,
        },
    )

    X_train, t_train, _ = matrix_xy(df, train_idx, "conversion")
    X_test, t_test, _ = matrix_xy(df, new_holdout_idx, "conversion")

    summaries = {}
    for outcome in OUTCOMES:
        print(f"\n--- Outcome: {outcome} ---")
        y_train = df.iloc[train_idx][outcome].to_numpy(dtype=np.int64)
        y_test = df.iloc[new_holdout_idx][outcome].to_numpy(dtype=np.int64)
        summaries[outcome] = run_outcome(
            outcome=outcome,
            X_train=X_train,
            t_train=t_train,
            y_train=y_train,
            X_test=X_test,
            t_test=t_test,
            y_test=y_test,
            test_row_ids=new_holdout_idx,
            out_dir=OUT_DIR,
        )
        rt = summaries[outcome]["runtime_seconds"]
        print(
            f"Done {outcome}: total={rt['total']:.1f}s "
            f"(fit+infer={rt['train_and_infer']:.1f}s, eval={rt['evaluation']:.1f}s)"
        )

    del df
    elapsed = time.perf_counter() - t_start
    env_info["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    env_info["total_runtime_seconds"] = elapsed
    _json_dump(OUT_DIR / "environment.json", env_info)
    _json_dump(
        OUT_DIR / "runtime.json",
        {
            "total_seconds": elapsed,
            "per_outcome": {k: v["runtime_seconds"] for k, v in summaries.items()},
        },
    )
    _json_dump(OUT_DIR / "run_summary.json", {"outcomes": summaries, "total_runtime_seconds": elapsed})

    print(f"\nArtifacts written under {OUT_DIR}")
    print(f"Total runtime: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
