#!/usr/bin/env python3
"""Stage B: minimum validated holdout uplift targeting benchmark.

Uses the official CRITEO-UPLIFTv2.1 parquet, fixed train/test sizes, corrected
T-/X-Learners, IPW policy value with e=0.85, and paired CIs at 10/20/30% budgets.

Does not overwrite Stage A artifacts. Writes aggregates under reports/holdout_v1/.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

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
    FittedTLearner,
    FittedXLearner,
    analytical_random_value,
    area_vs_random,
    assert_feature_cols,
    cumulative_policy_curve,
    decile_diagnostics,
    evaluate_policies_at_budgets,
    ipw_pseudo_outcome,
    make_disjoint_split,
    paired_policy_comparisons,
    policy_value,
    selection_mask,
    summarize_arm,
)

PARQUET_PATH = REPO_ROOT / "data" / "official" / "criteo-uplift-v2.1.official.parquet"
OUT_DIR = REPO_ROOT / "reports" / "holdout_v1"
EXPECTED_ROWS = 13_979_592
OUTCOMES = ("conversion", "visit")
POLICY_LABELS = {
    "random_analytical": "Random (analytical)",
    "response": "Response (μ₁)",
    "t_learner": "T-Learner",
    "x_learner": "X-Learner",
}
POLICY_COLORS = {
    "random_analytical": "#6b7280",
    "response": "#2563eb",
    "t_learner": "#d97706",
    "x_learner": "#059669",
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
    # Ensure numeric dtypes
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
    for c in ("treatment", "conversion", "visit", "exposure"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.int8)
    return df, n


def matrix_xy(
    df: pd.DataFrame,
    idx: np.ndarray,
    outcome: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert_feature_cols(FEATURE_COLS)
    sub = df.iloc[idx]
    # Guard: never pass forbidden columns into X
    X = sub[FEATURE_COLS].to_numpy(dtype=np.float64, copy=True)
    t = sub["treatment"].to_numpy(dtype=np.int64, copy=True)
    y = sub[outcome].to_numpy(dtype=np.int64, copy=True)
    exposure = sub["exposure"].to_numpy(dtype=np.int64, copy=True)
    if X.shape[1] != 12:
        raise RuntimeError("Feature matrix must have 12 columns")
    return X, t, y, exposure


def fit_and_score(
    X_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> Dict[str, np.ndarray]:
    t_learner = FittedTLearner().fit(X_train, t_train, y_train)
    x_learner = FittedXLearner(e=BENCHMARK_E).fit(
        X_train, t_train, y_train, t_learner=t_learner
    )
    return {
        "response": t_learner.predict_mu1(X_test),
        "t_learner": t_learner.predict_cate(X_test),
        "x_learner": x_learner.predict_cate(X_test),
    }


def plot_decile_ate(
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
    ax.errorbar(x, y, yerr=yerr, fmt="-o", color="#111827", ecolor="#9ca3af", capsize=3)
    ax.axhline(0.0, color="#9ca3af", lw=1)
    ax.set_xlabel("Predicted uplift decile (10 = highest)")
    ax.set_ylabel(f"Observed assignment effect on {outcome}")
    ax.set_title(f"{outcome.title()}: held-out effect by {model_name} uplift decile")
    ax.set_xticks(list(range(1, 11)))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_curves(
    curves: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    mean_z: float,
    outcome: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    fracs = np.linspace(0, 1, 101)
    ax.plot(
        fracs,
        fracs * mean_z,
        color=POLICY_COLORS["random_analytical"],
        lw=2,
        label=POLICY_LABELS["random_analytical"],
    )
    for name in ("response", "t_learner", "x_learner"):
        x, y = curves[name]
        ax.plot(x, y, color=POLICY_COLORS[name], lw=2, label=POLICY_LABELS[name])
    ax.set_xlabel("Targeting budget fraction")
    ax.set_ylabel(f"Incremental {outcome}s per eligible user (IPW)")
    ax.set_title(f"{outcome.title()}: cumulative incremental value vs budget")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_budget20_contrasts(
    contrasts: pd.DataFrame,
    outcome: str,
    out_path: Path,
) -> None:
    sub = contrasts[np.isclose(contrasts["budget"], 0.20)].copy()
    # Presentation order
    order = [
        "response_minus_random_analytical",
        "t_learner_minus_random_analytical",
        "x_learner_minus_random_analytical",
        "t_learner_minus_response",
        "x_learner_minus_response",
        "x_learner_minus_t_learner",
    ]
    labels = {
        "response_minus_random_analytical": "Response − Random",
        "t_learner_minus_random_analytical": "T-Learner − Random",
        "x_learner_minus_random_analytical": "X-Learner − Random",
        "t_learner_minus_response": "T-Learner − Response",
        "x_learner_minus_response": "X-Learner − Response",
        "x_learner_minus_t_learner": "X-Learner − T-Learner",
    }
    sub["order"] = sub["contrast"].map({c: i for i, c in enumerate(order)})
    sub = sub.sort_values("order")
    fig, ax = plt.subplots(figsize=(8, 5))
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
    ax.set_xlabel(f"Difference in incremental {outcome}s per eligible user (IPW)")
    ax.set_title(f"{outcome.title()}: paired policy differences at 20% budget (95% CI)")
    ax.grid(True, axis="x", alpha=0.3)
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
    scored = fit_and_score(X_train, t_train, y_train, X_test)
    scores = {
        "response": scored["response"],
        "t_learner": scored["t_learner"],
        "x_learner": scored["x_learner"],
    }
    z = ipw_pseudo_outcome(t_test, y_test, e=BENCHMARK_E)
    mean_z = float(z.mean())
    tie_keys = test_row_ids.astype(np.int64)

    policy_table = evaluate_policies_at_budgets(scores, z, tie_keys, budgets=DEFAULT_BUDGETS, mean_z=mean_z)
    contrasts = paired_policy_comparisons(scores, z, tie_keys, budgets=DEFAULT_BUDGETS, mean_z=mean_z)

    # Optional seeded random permutation sanity at 20%
    rng = np.random.default_rng(DEFAULT_SEED + 17)
    rand_scores = rng.random(len(z))
    g_rand_perm = policy_value(selection_mask(rand_scores, 0.20, tie_keys), z)
    g_rand_an = analytical_random_value(mean_z, 0.20)

    curves = {}
    area_rows = []
    grid = np.linspace(0.0, 1.0, 101)
    for name, s in scores.items():
        fr, vals = cumulative_policy_curve(s, z, tie_keys, grid=grid)
        curves[name] = (fr, vals)
        # sanity: start 0, end mean_z
        if abs(vals[0]) > 1e-12 or abs(vals[-1] - mean_z) > 1e-10:
            raise RuntimeError(f"Curve endpoints invalid for {name}")
        area_rows.append(
            {
                "policy": name,
                "area_between_curve_and_random": area_vs_random(fr, vals, mean_z),
                "mean_ipw_pseudo_outcome": mean_z,
            }
        )
    # Random curve area vs itself
    area_rows.append(
        {
            "policy": "random_analytical",
            "area_between_curve_and_random": 0.0,
            "mean_ipw_pseudo_outcome": mean_z,
        }
    )
    area_df = pd.DataFrame(area_rows)

    decile_t = decile_diagnostics(scores["t_learner"], t_test, y_test, tie_keys)
    decile_x = decile_diagnostics(scores["x_learner"], t_test, y_test, tie_keys)

    # Write artifacts
    odir = out_dir / outcome
    odir.mkdir(parents=True, exist_ok=True)
    policy_table.to_csv(odir / "policy_values_by_budget.csv", index=False)
    contrasts.to_csv(odir / "paired_contrasts.csv", index=False)
    area_df.to_csv(odir / "area_vs_random.csv", index=False)
    decile_t.to_csv(odir / "deciles_t_learner.csv", index=False)
    decile_x.to_csv(odir / "deciles_x_learner.csv", index=False)

    # Curve table for reproducibility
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

    plot_decile_ate(
        decile_t, outcome, "T-Learner", odir / "fig_decile_ate_t_learner.png"
    )
    plot_decile_ate(
        decile_x, outcome, "X-Learner", odir / "fig_decile_ate_x_learner.png"
    )
    plot_cumulative_curves(curves, mean_z, outcome, odir / "fig_cumulative_incremental.png")
    plot_budget20_contrasts(contrasts, outcome, odir / "fig_contrasts_budget20.png")

    elapsed = time.perf_counter() - t0
    summary = {
        "outcome": outcome,
        "mean_ipw_pseudo_outcome": mean_z,
        "test_arm_summary": summarize_arm(t_test, y_test),
        "train_arm_summary": summarize_arm(t_train, y_train),
        "random_perm_sanity_budget_20": {
            "analytical": g_rand_an,
            "seeded_permutation": g_rand_perm,
            "abs_diff": abs(g_rand_perm - g_rand_an),
            "note": "Permutation is an implementation sanity check; analytical random is primary.",
        },
        "policy_values_budget_20": policy_table[np.isclose(policy_table["budget"], 0.20)]
        .drop(columns=[], errors="ignore")
        .to_dict(orient="records"),
        "runtime_seconds": elapsed,
        "x_learner": {
            "blend": "tau = e * tau0 + (1 - e) * tau1",
            "e": BENCHMARK_E,
            "reused_t_learner_outcome_models": True,
            "stage2": "Ridge(alpha=1.0)",
            "stage1": "LogisticRegression(max_iter=1000, solver=lbfgs)",
        },
        "t_learner": {
            "formula": "tau = mu1 - mu0",
            "base": "LogisticRegression(max_iter=1000, solver=lbfgs)",
        },
        "response_policy": "rank by mu1 = P(Y=1 | X, T=1) from T-Learner treated model",
    }
    _json_dump(odir / "summary.json", summary)
    return summary


def main() -> int:
    print("=== Stage B: holdout uplift benchmark ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print(f"Loading {PARQUET_PATH} ...")
    df, n_rows = load_population(PARQUET_PATH)
    print(f"Rows: {n_rows:,}")

    train_idx, test_idx = make_disjoint_split(
        n_rows, train_n=DEFAULT_TRAIN_N, test_n=DEFAULT_TEST_N, seed=DEFAULT_SEED
    )
    print(
        f"Split: train={len(train_idx):,} test={len(test_idx):,} "
        f"intersect={len(np.intersect1d(train_idx, test_idx))}"
    )

    split_summary = {
        "parquet": str(PARQUET_PATH.relative_to(REPO_ROOT)),
        "n_population": n_rows,
        "train_n": int(len(train_idx)),
        "test_n": int(len(test_idx)),
        "seed": DEFAULT_SEED,
        "disjoint": True,
        "feature_cols": FEATURE_COLS,
        "forbidden_excluded": list(FORBIDDEN_FEATURE_COLS),
        "benchmark_e": BENCHMARK_E,
        "budgets": list(DEFAULT_BUDGETS),
        "outcomes": list(OUTCOMES),
        "train_treatment_rate": float(df.iloc[train_idx]["treatment"].mean()),
        "test_treatment_rate": float(df.iloc[test_idx]["treatment"].mean()),
        "train_conversion_rate": float(df.iloc[train_idx]["conversion"].mean()),
        "test_conversion_rate": float(df.iloc[test_idx]["conversion"].mean()),
        "train_visit_rate": float(df.iloc[train_idx]["visit"].mean()),
        "test_visit_rate": float(df.iloc[test_idx]["visit"].mean()),
        "train_n_treat": int(df.iloc[train_idx]["treatment"].sum()),
        "test_n_treat": int(df.iloc[test_idx]["treatment"].sum()),
        "train_n_control": int((df.iloc[train_idx]["treatment"] == 0).sum()),
        "test_n_control": int((df.iloc[test_idx]["treatment"] == 0).sum()),
        "train_conversion_positives": int(df.iloc[train_idx]["conversion"].sum()),
        "test_conversion_positives": int(df.iloc[test_idx]["conversion"].sum()),
        "train_visit_positives": int(df.iloc[train_idx]["visit"].sum()),
        "test_visit_positives": int(df.iloc[test_idx]["visit"].sum()),
    }
    # exposure must not be used as feature; record prevalence only
    split_summary["test_exposure_rate"] = float(df.iloc[test_idx]["exposure"].mean())
    _json_dump(OUT_DIR / "split_summary.json", split_summary)
    print("Split summary written.")

    # Shared design matrices for treatment; outcomes extracted per target
    X_train, t_train, _, _ = matrix_xy(df, train_idx, "conversion")
    X_test, t_test, _, _ = matrix_xy(df, test_idx, "conversion")
    # Confirm exposure/outcomes not in X by construction
    assert X_train.shape[1] == 12 and X_test.shape[1] == 12

    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": __import__("pyarrow").__version__,
        "sklearn": __import__("sklearn").__version__,
        "matplotlib": __import__("matplotlib").__version__,
        "reproduction_commands": [
            "uv sync --locked",
            "uv run --locked python -m unittest tests.test_stage_b_correctness -v",
            "uv run --locked python scripts/stage_b_holdout_benchmark.py",
        ],
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_dump(OUT_DIR / "environment.json", env_info)

    config = {
        "protocol": {
            "train_n": DEFAULT_TRAIN_N,
            "test_n": DEFAULT_TEST_N,
            "seed": DEFAULT_SEED,
            "budgets": list(DEFAULT_BUDGETS),
            "e": BENCHMARK_E,
            "features": FEATURE_COLS,
            "tie_breaking": "np.lexsort((row_index, -scores))  # last key primary",
            "estimand": (
                "Benchmark-scale incremental value of assignment-targeting policies "
                "on privacy-processed labels; not advertiser ROI or exposure effects."
            ),
            "uncertainty": (
                "Paired normal CI on mean(π_a Z - π_b Z), conditional on fitted models "
                "and realized selection masks; excludes training variability."
            ),
        },
        "models": {
            "response": "P(Y=1|X,T=1) logistic from T-Learner",
            "t_learner": "logistic mu1 - mu0",
            "x_learner": "logistic stage-1 + Ridge stage-2; tau=e*tau0+(1-e)*tau1 with e=0.85",
        },
        "frozen_before_test_metrics": True,
    }
    _json_dump(OUT_DIR / "run_config.json", config)

    summaries = {}
    for outcome in OUTCOMES:
        print(f"\n--- Outcome: {outcome} ---")
        y_train = df.iloc[train_idx][outcome].to_numpy(dtype=np.int64)
        y_test = df.iloc[test_idx][outcome].to_numpy(dtype=np.int64)
        summaries[outcome] = run_outcome(
            outcome=outcome,
            X_train=X_train,
            t_train=t_train,
            y_train=y_train,
            X_test=X_test,
            t_test=t_test,
            y_test=y_test,
            test_row_ids=test_idx,
            out_dir=OUT_DIR,
        )
        print(f"Done {outcome} in {summaries[outcome]['runtime_seconds']:.1f}s")

    # Free memory hint
    del df

    elapsed = time.perf_counter() - t_start
    env_info["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    env_info["total_runtime_seconds"] = elapsed
    _json_dump(OUT_DIR / "environment.json", env_info)
    _json_dump(OUT_DIR / "run_summary.json", {"outcomes": summaries, "total_runtime_seconds": elapsed})

    print(f"\nArtifacts written under {OUT_DIR}")
    print(f"Total runtime: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
