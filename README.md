# Causal Uplift Modeling on the Criteo Advertising Benchmark

Measuring advertising **incrementality**—how many conversions would not have occurred without the campaign—is a different problem from predicting who is likely to convert. Response models rank users by \(P(Y=1 \mid X)\); uplift models estimate the **incremental treatment effect** \(E[Y(1)-Y(0) \mid X]\), which is the quantity needed to allocate a limited treatment budget to users who are most influenced by the intervention.

This repository implements a causal analysis pipeline on the public **CRITEO-UPLIFTv2.1** advertising uplift benchmark. The currently supported empirical result is a full-population **average treatment effect (ATE)** of randomized **treatment assignment** on conversion and visit. Meta-learners and targeting metrics are present as exploratory prototypes and are not yet validated on an independent holdout.

---

## Dataset and experimental design

**Release:** [CRITEO-UPLIFTv2.1](https://huggingface.co/datasets/criteo/criteo-uplift) (Diemert et al., AdKDD 2018; v2 design discussed in [arXiv:2111.10106](https://arxiv.org/abs/2111.10106))

| Attribute | Value |
| --- | --- |
| Observations | 13,979,592 |
| Features | 12 anonymized numerical covariates (`f0`–`f11`) |
| Treatment assignment rate | ≈ 85% |
| Conversion rate | ≈ 0.292% |
| Visit rate | ≈ 4.699% |
| Outcomes | Binary `conversion`, `visit` |
| Exposure | Binary `exposure` (actual ad exposure; distinct from assignment) |

### Identification context

The public file aggregates several advertiser incrementality tests in which a random subset of users is withheld from targeting. In v2, tests are **rebalanced to a common global treatment ratio** so that rows are closer to draws from a shared \(P_{X,Y,T}\). The intended public estimand is therefore a **benchmark assignment effect**, not the original advertisers’ live campaign ATEs.

**Assignment vs exposure.** `treatment` records randomized eligibility / assignment. `exposure` records whether advertising was effectively delivered. Analyses in this project that report ATE use **assignment → outcome** (intent-to-treat style on the released labels).

**Privacy processing.** Labels were subjected to **non-uniform negative sampling** so that original absolute incrementality cannot be recovered. Reported effects are meaningful for method benchmarking on the released distribution; they are **not** advertiser ROI and are **not** exposure effects.

### Data preparation

Official compressed CSV is obtained from Hugging Face (`criteo-research-uplift-v2.1.csv.gz`), converted to Parquet without row filtering or deduplication, and stored locally under `data/official/` (gitignored). Aggregate provenance and baselines used for the results below are stored under `docs/stage_a_v1/`. Raw user-level files are not committed.

---

## Methodology

| Component | Status |
| --- | --- |
| Full-data difference-in-means ATE on official v2.1 | **Supported** (primary result) |
| Constant-propensity IPW sanity check (\(e = N_t/N\)) | **Supported** as algebraic check only |
| EDA / covariate balance diagnostics | Implemented (exploratory) |
| Logistic adjustment, estimated propensity, IPW, matching | Implemented (exploratory; not re-run as supported results on the official full file) |
| Bin-wise CATE / heterogeneity | Implemented (exploratory) |
| T-Learner / X-Learner | Implemented as prototypes |
| Holdout targeting / Qini policy evaluation | **Planned** |

### Supported causal baseline

Under randomized assignment in the released design, the population ATE is identified by the difference in mean outcomes between assigned and control units. Standard errors use a Wald interval under individual-level Bernoulli sampling variance for binary outcomes (same construction as the project’s difference-in-means helper).

With known constant propensity equal to the empirical treatment share, Horvitz–Thompson IPW coincides with difference-in-means; agreement is used only as an implementation check, not as separate causal evidence.

### Exploratory components

Balance checks, regression adjustment, estimated-propensity IPW/matching, subgroup CATE, and T-/X-Learners exist under `src/` and `pipeline.py`. They illustrate a broader causal ML workflow but **have not been validated as supported findings on the official full-population release**, and uplift scoring has not been evaluated on an independent holdout. They should not be read as production targeting evidence.

---

## Results

Primary estimand: **benchmark-scale average effect of treatment assignment** on the privacy-processed outcomes in CRITEO-UPLIFTv2.1 (\(N = 13{,}979{,}592\); \(N_t = 11{,}882{,}655\), \(N_c = 2{,}096{,}937\)).

| Outcome | Treatment rate | Control rate | Absolute effect | Relative lift | 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conversion | 0.308946% | 0.193759% | +0.115187 pp | +59.45% | [0.10845, 0.12192] |
| Visit | 4.85434% | 3.82010% | +1.03424 pp | +27.07% | [1.00556, 1.06292] |

Artifacts: `docs/stage_a_v1/baseline_results.csv`, `conversion_baseline.json`, `visit_baseline.json`.

**Interpretation.** These are assignment effects on the released benchmark distribution. They are not original advertiser campaign incrementality, not exposure effects, and not dollar ROI (cost and revenue are unavailable).

**Interval assumptions.** Confidence intervals assume independent individual-level sampling with binary outcomes and use a normal approximation (Wald). They do not account for unreleased multi-test clustering structure beyond what the v2 rebalancing already encodes in the public file.

---

## From causal estimation to targeting

When treatment is budget-constrained, ranking users by estimated conditional average treatment effect (CATE) / uplift can prioritize treatment toward units with the largest expected incremental response—unlike ranking by conversion propensity alone, which favors likely converters regardless of incrementality.

A complete targeting evaluation would compare, on a **held-out** sample and at fixed budget fractions:

1. **Random** allocation  
2. **Conventional response** modeling (\(P(Y=1 \mid X, T=1)\))  
3. **T-Learner**  
4. **X-Learner**

Prototype T-/X-Learner code is in the repository. **Independent holdout evaluation, baseline policy comparisons, and uncertainty for policy metrics are planned and not reported here.**

---

## Repository architecture

```
├── data/
│   ├── official/          # Local official gz + clean Parquet (gitignored binaries)
│   └── historical/        # Preserved legacy local artifacts (gitignored binaries)
├── docs/
│   └── stage_a_v1/        # Supported aggregate baseline + provenance
├── notebooks/             # Exploratory EDA notebook
├── reports/               # Exploratory experimental CSVs / plots
├── scripts/
│   └── stage_a_recover_and_baseline.py   # Official data → supported ATE
├── src/
│   ├── etl/               # Download / CSV → Parquet helpers
│   ├── eda/               # Balance diagnostics & plotting
│   └── estimation/        # Baseline, propensity, heterogeneity, uplift
├── pipeline.py            # Multi-step exploratory CLI (paths / eval not fully aligned)
├── pyproject.toml         # Canonical dependency pins (uv, non-packaged)
├── uv.lock                # Locked transitive dependency graph
├── .python-version        # 3.12
└── README.md
```

**Functional today for the supported result:** `scripts/stage_a_recover_and_baseline.py` plus aggregates in `docs/stage_a_v1/`.

**Exploratory:** `pipeline.py` and modules under `src/estimation/` beyond difference-in-means. The multi-step CLI still expects legacy dataset paths and is not advertised as a turnkey end-to-end run on the official release.

---

## Reproducibility and usage

### Environment (uv)

Dependencies are managed with [`uv`](https://github.com/astral-sh/uv) via `pyproject.toml` + `uv.lock`. The project is **not** installed as a package (`tool.uv.package = false`). A single project-local `.venv` (gitignored) is shared by all experiments.

```bash
# Create / refresh the locked environment (Python 3.12)
uv sync --locked

# Optional: activate for interactive shells / notebooks
source .venv/bin/activate
```

Pinned direct dependencies (from the former `requirements.txt`): `pandas==2.3.3`, `pyarrow==14.0`, `numpy==1.26`, `matplotlib==3.8`, `seaborn==0.13.2`, `requests==2.31`, `tqdm==4.66`, `ipykernel==6.29`, `scipy==1.15.3`, `graphviz==0.20.1`, `scikit-learn==1.7.2`, `statsmodels==0.14.5`.

The supported Stage A baseline was originally computed on **Python 3.9.6** with the subset `pandas` / `pyarrow` / `numpy` / `requests` / `tqdm`. The same pins remain in the lockfile; the shared environment now uses **Python 3.12** so the full exploratory stack (notably SciPy / scikit-learn) can coexist.

### Supported baseline (verified)

```bash
uv sync --locked

mkdir -p data/official
curl -L --fail -o data/official/criteo-research-uplift-v2.1.csv.gz \
  "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"

# Optional integrity check (expected SHA256):
# 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc
shasum -a 256 data/official/criteo-research-uplift-v2.1.csv.gz

uv run python scripts/stage_a_recover_and_baseline.py
```

The script writes a clean Parquet under `data/official/` and recomputes aggregate ATE outputs (default script output directory: `reports/stage_a_v1/`). The numerical results reported above match the aggregates in `docs/stage_a_v1/`.

Do **not** commit raw CSV/Parquet user-level files.

---

## Limitations and future work

- Absolute effects are **benchmark-specific** and distorted by privacy sampling; they are not live-campaign ROI.
- Conversions are rare and the design is treatment-heavy (~85% assigned), which affects precision and modeling difficulty.
- Heterogeneity analysis and uplift meta-learners remain **exploratory**.
- **Independent holdout** evaluation of targeting policies is not yet completed.
- Comparisons against random and response baselines, with uncertainty for policy metrics, are pending.
- Cost and revenue data needed for monetary ROI are unavailable in the public release.

**Planned directions:** holdout train/validation/test uplift evaluation; corrected and carefully validated meta-learner comparisons; optional stronger base learners and uncertainty quantification for ranking metrics—without treating absolute benchmark ATEs as advertiser business truth.

---

## References

1. Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift Modeling*. AdKDD 2018 Workshop (in conjunction with KDD 2018). [PDF](http://papers.adkdd.org/2018/papers/adkdd18-diemert-large-scale.pdf)

2. Diemert, E., et al. (2021). *A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling*. [arXiv:2111.10106](https://arxiv.org/abs/2111.10106) (CRITEO-UPLIFTv2 design and evaluation discussion).

3. Dataset card: [Hugging Face — `criteo/criteo-uplift`](https://huggingface.co/datasets/criteo/criteo-uplift)

4. Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *Proceedings of the National Academy of Sciences*, 116(10), 4156–4165. [doi:10.1073/pnas.1804597116](https://doi.org/10.1073/pnas.1804597116)

```bibtex
@inproceedings{Diemert2018,
  author    = {Diemert, Eustache and Betlei, Artem and Renaudin, Christophe and Amini, Massih-Reza},
  title     = {A Large Scale Benchmark for Uplift Modeling},
  booktitle = {Proceedings of the AdKDD and TargetAd Workshop, KDD},
  year      = {2018}
}
```
