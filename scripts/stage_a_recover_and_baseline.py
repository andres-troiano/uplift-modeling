#!/usr/bin/env python3
"""Stage A: recover official CRITEO-UPLIFTv2.1 parquet and recompute causal baseline.

Minimal-scope remediation script. No dedupe, no row filtering, no outcome-dependent
sampling. Does not overwrite historical reports or the legacy 12.3M parquet.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = REPO_ROOT / "data" / "official"
GZ_NAME = "criteo-research-uplift-v2.1.csv.gz"
GZ_PATH = OFFICIAL_DIR / GZ_NAME
PARQUET_PATH = OFFICIAL_DIR / "criteo-uplift-v2.1.official.parquet"
PROVENANCE_PATH = OFFICIAL_DIR / "provenance.json"
REPORTS_DIR = REPO_ROOT / "reports" / "stage_a_v1"
EXPECTED_ROWS = 13_979_592
EXPECTED_TREATMENT_RATIO = 0.85
EXPECTED_CONVERSION_RATE = 0.00292
EXPECTED_VISIT_RATE = 0.046992
EXPECTED_COLS = [
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11",
    "treatment", "conversion", "visit", "exposure",
]
SOURCE_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
HF_LFS_OID = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
HISTORICAL_ATE_CONVERSION = 0.001563  # notebook full-data DIM on 12.3M file
RATE_TOL = 5e-5  # published rates are ~5–6 significant digits


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def coerce_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Minimal coercion: numeric features as float64; binary labels as int8."""
    out = chunk.copy()
    for col in EXPECTED_COLS[:12]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in ("treatment", "conversion", "visit", "exposure"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int8")
    return out


def csv_gz_to_parquet(gz_path: Path, parquet_path: Path, chunksize: int = 1_000_000) -> int:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if parquet_path.exists():
        parquet_path.unlink()

    total_rows = 0
    writer: Optional[pq.ParquetWriter] = None
    with gzip.open(gz_path, "rt") as f:
        reader = pd.read_csv(f, chunksize=chunksize, low_memory=False)
        for i, chunk in enumerate(reader, start=1):
            missing = [c for c in EXPECTED_COLS if c not in chunk.columns]
            if missing:
                raise ValueError(f"Missing columns in chunk {i}: {missing}")
            chunk = coerce_chunk(chunk[EXPECTED_COLS])
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(parquet_path, table.schema, compression="snappy")
            writer.write_table(table)
            total_rows += len(chunk)
            print(f"  wrote chunk {i}, rows so far: {total_rows:,}")
    if writer is not None:
        writer.close()
    return total_rows


def aggregate_stats(parquet_path: Path) -> Dict[str, Any]:
    """Stream aggregates for integrity + DIM without loading full frame into RAM."""
    pf = pq.ParquetFile(parquet_path)
    n = 0
    miss = {c: 0 for c in EXPECTED_COLS}
    domains: Dict[str, set] = {c: set() for c in ("treatment", "conversion", "visit", "exposure")}

    # counts for treatment x outcomes
    n_t = n_c = 0
    y_conv_t = y_conv_c = 0
    y_visit_t = y_visit_c = 0

    for batch in pf.iter_batches(batch_size=1_000_000, columns=EXPECTED_COLS):
        df = batch.to_pandas()
        n += len(df)
        for c in EXPECTED_COLS:
            miss[c] += int(df[c].isna().sum())
        for c in domains:
            vals = df[c].dropna().unique().tolist()
            domains[c].update(int(v) for v in vals)

        t = df["treatment"].astype("int64")
        treat_mask = t == 1
        ctrl_mask = t == 0
        n_t += int(treat_mask.sum())
        n_c += int(ctrl_mask.sum())
        y_conv_t += int(df.loc[treat_mask, "conversion"].sum())
        y_conv_c += int(df.loc[ctrl_mask, "conversion"].sum())
        y_visit_t += int(df.loc[treat_mask, "visit"].sum())
        y_visit_c += int(df.loc[ctrl_mask, "visit"].sum())

    schema = {f.name: str(f.type) for f in pf.schema_arrow}

    def outcome_block(name: str, yt: int, yc: int) -> Dict[str, Any]:
        p_t = yt / n_t if n_t else float("nan")
        p_c = yc / n_c if n_c else float("nan")
        ate = p_t - p_c
        se = math.sqrt(p_t * (1 - p_t) / max(1, n_t) + p_c * (1 - p_c) / max(1, n_c))
        z = 1.96
        rel = ate / p_c if p_c else float("nan")
        return {
            "outcome": name,
            "population_size": int(n),
            "n_treat": int(n_t),
            "n_control": int(n_c),
            "outcome_count_treat": int(yt),
            "outcome_count_control": int(yc),
            "rate_treat": float(p_t),
            "rate_control": float(p_c),
            "overall_rate": float((yt + yc) / n) if n else float("nan"),
            "ate_abs": float(ate),
            "relative_lift": float(rel),
            "se": float(se),
            "ci95_low": float(ate - z * se),
            "ci95_high": float(ate + z * se),
            "estimand": (
                "Benchmark-scale assignment effect (ITT-style) of treatment assignment "
                "on the released privacy-processed labels; not original advertiser "
                "campaign incrementality or advertising exposure effect."
            ),
        }

    return {
        "n_rows": int(n),
        "n_treat": int(n_t),
        "n_control": int(n_c),
        "treatment_ratio": float(n_t / n) if n else float("nan"),
        "conversion_rate": float((y_conv_t + y_conv_c) / n) if n else float("nan"),
        "visit_rate": float((y_visit_t + y_visit_c) / n) if n else float("nan"),
        "missing_counts": miss,
        "domains": {k: sorted(v) for k, v in domains.items()},
        "schema": schema,
        "conversion_baseline": outcome_block("conversion", y_conv_t, y_conv_c),
        "visit_baseline": outcome_block("visit", y_visit_t, y_visit_c),
    }


def constant_propensity_ipw_sanity(
    n_t: int,
    n_c: int,
    yt: int,
    yc: int,
) -> Dict[str, Any]:
    """Constant-propensity IPW using empirical e = n_t / n must equal DIM.

    Algebraically, with e = N_t / N:
      IPW = (1/N) * [ sum_{T=1} Y/e  - sum_{T=0} Y/(1-e) ]
          = Ybar_t - Ybar_c
    """
    n = n_t + n_c
    e = n_t / n
    ybar_t = yt / n_t
    ybar_c = yc / n_c
    dim = ybar_t - ybar_c
    # Horvitz–Thompson form that equals DIM when e is empirical assignment rate
    ipw = (yt / e - yc / (1 - e)) / n
    # Explicit weighted means form
    ipw_hajek_like = ybar_t - ybar_c  # with constant e, HT == DIM
    return {
        "empirical_propensity": float(e),
        "diff_in_means": float(dim),
        "constant_propensity_ipw": float(ipw),
        "abs_diff_ipw_vs_dim": float(abs(ipw - dim)),
        "algebraic_identity": "With e = N_t/N, HT IPW equals difference-in-means exactly.",
        "note": (
            "This is an implementation sanity check, not independent robustness evidence."
        ),
        "agree": bool(abs(ipw - dim) < 1e-12),
    }


def verify_integrity(stats: Dict[str, Any]) -> Tuple[bool, List[str]]:
    checks: List[str] = []
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        checks.append(f"[{status}] {msg}")
        if not cond:
            ok = False

    check(stats["n_rows"] == EXPECTED_ROWS, f"rows == {EXPECTED_ROWS:,} (got {stats['n_rows']:,})")
    check(
        abs(stats["treatment_ratio"] - EXPECTED_TREATMENT_RATIO) <= RATE_TOL,
        f"treatment_ratio ≈ {EXPECTED_TREATMENT_RATIO} (got {stats['treatment_ratio']:.6f})",
    )
    check(
        abs(stats["conversion_rate"] - EXPECTED_CONVERSION_RATE) <= RATE_TOL,
        f"conversion_rate ≈ {EXPECTED_CONVERSION_RATE} (got {stats['conversion_rate']:.6f})",
    )
    check(
        abs(stats["visit_rate"] - EXPECTED_VISIT_RATE) <= RATE_TOL,
        f"visit_rate ≈ {EXPECTED_VISIT_RATE} (got {stats['visit_rate']:.6f})",
    )
    check(list(stats["schema"].keys()) == EXPECTED_COLS or set(stats["schema"]) >= set(EXPECTED_COLS),
          f"schema contains expected columns")
    check(all(v == 0 for v in stats["missing_counts"].values()), f"no missing values")
    for col in ("treatment", "conversion", "visit", "exposure"):
        check(stats["domains"][col] == [0, 1], f"{col} domain is {{0,1}} (got {stats['domains'][col]})")
    return ok, checks


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def baseline_to_rows(block: Dict[str, Any], ipw: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "method": "diff_in_means",
            "outcome": block["outcome"],
            "population_size": block["population_size"],
            "n_treat": block["n_treat"],
            "n_control": block["n_control"],
            "outcome_count_treat": block["outcome_count_treat"],
            "outcome_count_control": block["outcome_count_control"],
            "rate_treat": block["rate_treat"],
            "rate_control": block["rate_control"],
            "overall_rate": block["overall_rate"],
            "ate_abs": block["ate_abs"],
            "relative_lift": block["relative_lift"],
            "se": block["se"],
            "ci95_low": block["ci95_low"],
            "ci95_high": block["ci95_high"],
            "estimand": block["estimand"],
        },
        {
            "method": "constant_propensity_ipw_sanity",
            "outcome": block["outcome"],
            "population_size": block["population_size"],
            "n_treat": block["n_treat"],
            "n_control": block["n_control"],
            "outcome_count_treat": block["outcome_count_treat"],
            "outcome_count_control": block["outcome_count_control"],
            "rate_treat": block["rate_treat"],
            "rate_control": block["rate_control"],
            "overall_rate": block["overall_rate"],
            "ate_abs": ipw["constant_propensity_ipw"],
            "relative_lift": block["relative_lift"],
            "se": block["se"],
            "ci95_low": block["ci95_low"],
            "ci95_high": block["ci95_high"],
            "estimand": (
                "Sanity check only: constant-propensity HT IPW with e=N_t/N; "
                "algebraically identical to difference-in-means. Not independent evidence."
            ),
            "abs_diff_vs_dim": ipw["abs_diff_ipw_vs_dim"],
            "agree_with_dim": ipw["agree"],
        },
    ]


def main() -> int:
    print("=== Stage A: dataset recovery + causal baseline ===")
    if not GZ_PATH.exists():
        raise FileNotFoundError(f"Missing official gz: {GZ_PATH}")

    file_hash = sha256_file(GZ_PATH)
    file_size = GZ_PATH.stat().st_size
    print(f"Source gz: {GZ_PATH}")
    print(f"SHA256: {file_hash}")
    print(f"Size:   {file_size}")
    if file_hash != HF_LFS_OID:
        print("WARNING: SHA256 does not match Hugging Face LFS oid.")

    print(f"Converting gz → parquet (no dedupe): {PARQUET_PATH}")
    n_written = csv_gz_to_parquet(GZ_PATH, PARQUET_PATH)
    print(f"Rows written: {n_written:,}")

    print("Computing integrity stats + baseline...")
    stats = aggregate_stats(PARQUET_PATH)
    ok, checks = verify_integrity(stats)
    for line in checks:
        print(line)

    if not ok:
        print("STOP: integrity checks failed. Not writing accepted baseline artifacts.")
        write_json(REPORTS_DIR / "integrity_checks_FAILED.json", {"checks": checks, "stats": stats})
        return 1

    conv = stats["conversion_baseline"]
    visit = stats["visit_baseline"]
    ipw_conv = constant_propensity_ipw_sanity(
        conv["n_treat"], conv["n_control"],
        conv["outcome_count_treat"], conv["outcome_count_control"],
    )
    ipw_visit = constant_propensity_ipw_sanity(
        visit["n_treat"], visit["n_control"],
        visit["outcome_count_treat"], visit["outcome_count_control"],
    )

    provenance = {
        "dataset_version": "CRITEO-UPLIFTv2.1",
        "source_url": SOURCE_URL,
        "source_page": "https://huggingface.co/datasets/criteo/criteo-uplift",
        "alternate_documented_url": "http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz",
        "alternate_url_status": "404 as of Stage A recovery attempt",
        "source_filename": GZ_NAME,
        "source_sha256": file_hash,
        "huggingface_lfs_oid": HF_LFS_OID,
        "source_bytes": file_size,
        "recovered_at_utc": datetime.now(timezone.utc).isoformat(),
        "processing": {
            "deduplication": False,
            "row_filtering": False,
            "outcome_dependent_sampling": False,
            "feature_transforms": (
                "Minimal coercion only: f0–f11 → float64; "
                "treatment/conversion/visit/exposure → Int8. No scaling/encoding."
            ),
            "chunksize": 1_000_000,
            "compression": "snappy",
            "script": "scripts/stage_a_recover_and_baseline.py",
        },
        "output_parquet": str(PARQUET_PATH.relative_to(REPO_ROOT)),
        "expected_published_stats": {
            "rows": EXPECTED_ROWS,
            "treatment_ratio": EXPECTED_TREATMENT_RATIO,
            "conversion_rate": EXPECTED_CONVERSION_RATE,
            "visit_rate": EXPECTED_VISIT_RATE,
        },
        "observed_stats": {
            "rows": stats["n_rows"],
            "treatment_ratio": stats["treatment_ratio"],
            "conversion_rate": stats["conversion_rate"],
            "visit_rate": stats["visit_rate"],
            "missing_counts": stats["missing_counts"],
            "domains": stats["domains"],
        },
        "integrity_checks": checks,
        "integrity_passed": True,
    }
    write_json(PROVENANCE_PATH, provenance)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = baseline_to_rows(conv, ipw_conv) + baseline_to_rows(visit, ipw_visit)
    baseline_df = pd.DataFrame(rows)
    baseline_csv = REPORTS_DIR / "baseline_results.csv"
    baseline_df.to_csv(baseline_csv, index=False)

    comparison = {
        "historical_dataset_rows": 12_323_845,
        "historical_conversion_ate_diff_in_means": HISTORICAL_ATE_CONVERSION,
        "historical_source": (
            "notebooks/01_eda_uplift.ipynb full-data naïve ATE on pre-remediation parquet"
        ),
        "official_dataset_rows": stats["n_rows"],
        "official_conversion_ate_diff_in_means": conv["ate_abs"],
        "official_conversion_ci95": [conv["ci95_low"], conv["ci95_high"]],
        "official_visit_ate_diff_in_means": visit["ate_abs"],
        "official_visit_ci95": [visit["ci95_low"], visit["ci95_high"]],
        "conversion_ate_delta_official_minus_historical": conv["ate_abs"] - HISTORICAL_ATE_CONVERSION,
        "note": (
            "Historical ATE was computed on a selection-distorted 12.3M-row file; "
            "official result supersedes it for Stage A baseline claims."
        ),
    }
    write_json(REPORTS_DIR / "comparison_vs_historical.json", comparison)
    write_json(REPORTS_DIR / "integrity_checks.json", {"checks": checks, "passed": True})
    write_json(REPORTS_DIR / "conversion_baseline.json", {**conv, "ipw_sanity": ipw_conv})
    write_json(REPORTS_DIR / "visit_baseline.json", {**visit, "ipw_sanity": ipw_visit})
    write_json(REPORTS_DIR / "provenance.json", provenance)

    print("\n=== Corrected conversion ATE ===")
    print(json.dumps(conv, indent=2))
    print("\n=== Corrected visit ATE ===")
    print(json.dumps(visit, indent=2))
    print("\n=== IPW sanity (conversion) ===")
    print(json.dumps(ipw_conv, indent=2))
    print("\n=== Comparison vs historical ===")
    print(json.dumps(comparison, indent=2))
    print(f"\nArtifacts written under {REPORTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
