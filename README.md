# Causal Uplift Modeling on the Criteo Advertising Benchmark

Measuring advertising **incrementality**—how many conversions would not have occurred without the campaign—is a different problem from predicting who is likely to convert. Response models rank users by \(P(Y=1 \mid X)\); uplift models estimate the **incremental treatment effect** \(E[Y(1)-Y(0) \mid X]\), which is the quantity needed to allocate a limited treatment budget to users who are most influenced by the intervention.

This repository implements a causal analysis pipeline on the public **CRITEO-UPLIFTv2.1** advertising uplift benchmark. Supported results are (1) a full-population **average treatment effect (ATE)** of randomized **treatment assignment** on conversion and visit, and (2) a **held-out targeting benchmark** comparing random, response, T-Learner, and corrected X-Learner policies under a fixed IPW evaluation protocol.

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
| Full-data difference-in-means ATE on official v2.1 | **Supported** |
| Constant-propensity IPW sanity check (\(e = N_t/N\)) | **Supported** as algebraic check only |
| Holdout targeting: random / response / T- / X-Learner | **Supported** (`reports/holdout_v1/`) |
| EDA / covariate balance diagnostics | Implemented (exploratory) |
| Logistic adjustment, estimated propensity, IPW, matching | Implemented (exploratory; not re-run as supported results on the official full file) |
| Bin-wise CATE / heterogeneity | Implemented (exploratory) |
| Legacy in-sample uplift CLI (`pipeline.py` / `uplift.py`) | Prototype only (not the supported holdout result) |

### Supported causal baseline

Under randomized assignment in the released design, the population ATE is identified by the difference in mean outcomes between assigned and control units. Standard errors use a Wald interval under individual-level Bernoulli sampling variance for binary outcomes (same construction as the project’s difference-in-means helper).

With known constant propensity equal to the empirical treatment share, Horvitz–Thompson IPW coincides with difference-in-means; agreement is used only as an implementation check, not as separate causal evidence.

### Supported holdout targeting protocol

On a disjoint 500k / 2M train–test draw from the official file (seed 42; features `f0`–`f11` only), policies are ranked and evaluated with IPW pseudo-outcomes at documented propensity \(e=0.85\):

\[
Z_i = \frac{T_i Y_i}{e} - \frac{(1-T_i) Y_i}{1-e}, \qquad
G(\pi_k)=\frac1n\sum_i \pi_k(X_i) Z_i.
\]

Budgets \(k\in\{0.1,0.2,0.3\}\). X-Learner uses the canonical blend \(\tau=e\tau_0+(1-e)\tau_1\). Paired 95% CIs use per-observation contributions \((\pi_a-\pi_b)Z\) (vs random: \(kZ\)) and are **conditional on fitted models and realized masks**; they are pointwise and not multiplicity-adjusted. Non-significance does not imply equivalence. Area-vs-random is descriptive unless uncertainty for area differences is estimated.

**Propensity note.** The public file’s marginal assignment rate is ≈85%, but score-selected top strata show **higher empirical treatment prevalence** (often \(z\gg 3\) vs Bernoulli 0.85). Primary metrics still use HT with constant \(e=0.85\). A descriptive sensitivity using \(k\times\) within-selection difference-in-means leaves **policy rankings unchanged** (`reports/holdout_v1/sensitivity/`); it does not prove absence of residual \(T\)–\(X\) dependence inside those strata.

### Exploratory components

Balance checks, regression adjustment, estimated-propensity IPW/matching, and the legacy in-sample uplift path under `pipeline.py` remain exploratory. They should not be read as production targeting evidence.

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

### Held-out targeting (verified)

Same official population; train 500,000 / test 2,000,000; budgets 10–30%. Metric: incremental outcomes **per eligible user** under IPW (\(e=0.85\)).

| Outcome @ 20% budget | Best policy | \(G\) per eligible | Gain vs random | vs response |
| --- | --- | ---: | ---: | --- |
| Conversion | Response (\(\mu_1\)) | 0.001065 | +0.000835 (sig.) | — |
| Conversion | X-Learner | 0.001027 | +0.000797 (sig.) | −0.000038 (response better) |
| Conversion | T-Learner | 0.000954 | +0.000724 (sig.) | −0.000111 (response better) |
| Visit | X-Learner | 0.009743 | +0.007632 (sig.) | +0.000179 (n.s.) |
| Visit | Response (\(\mu_1\)) | 0.009564 | +0.007453 (sig.) | — |
| Visit | T-Learner | 0.008328 | +0.006218 (sig.) | −0.001235 (response better) |

Artifacts: `reports/holdout_v1/`; narrative: `docs/stage_b_holdout_report.md`.

**Interpretation.** All scored policies beat random. On conversion, logistic uplift learners do **not** beat response modeling. On visit, X-Learner leads on point estimates / area-vs-random; the X−response gap is significant at 10% but not at 20–30% (non-significance ≠ equivalence). These are **benchmark ranking** results on privacy-processed labels under a fixed evaluation protocol—not revenue/ROI, and not a claim that constant \(e(x)=0.85\) holds inside score-selected segments. Use `scripts/stage_b_holdout_benchmark.py` / `src/estimation/holdout.py` for the validated protocol—not the legacy in-sample `pipeline.py` / `uplift.py` path.

---

## From causal estimation to targeting

When treatment is budget-constrained, ranking by estimated CATE can differ from ranking by conversion propensity. The supported holdout comparison evaluates exactly:

1. **Random** allocation (analytical expectation)  
2. **Response** modeling (\(P(Y=1 \mid X, T=1)\))  
3. **T-Learner**  
4. **X-Learner** (corrected blend)

On this benchmark and base-learner setup, beating random is necessary but not sufficient: a response baseline is the relevant competitor.

---

## Repository architecture

```
├── data/
│   ├── official/          # Local official gz + clean Parquet (gitignored binaries)
│   └── historical/        # Preserved legacy local artifacts (gitignored binaries)
├── docs/
│   ├── stage_a_v1/        # Supported aggregate ATE + provenance
│   └── stage_b_holdout_report.md
├── notebooks/             # Exploratory EDA notebook
├── reports/
│   └── holdout_v1/        # Supported holdout targeting aggregates + figures
├── scripts/
│   ├── stage_a_recover_and_baseline.py
│   └── stage_b_holdout_benchmark.py
├── src/estimation/
│   └── holdout.py         # Stage B learners, IPW metrics, CIs
├── tests/
│   └── test_stage_b_correctness.py
├── pipeline.py            # Multi-step exploratory CLI (paths / eval not fully aligned)
├── pyproject.toml
├── uv.lock
├── .python-version
└── README.md
```

**Supported:** Stage A baseline script + `docs/stage_a_v1/`; Stage B holdout script + `reports/holdout_v1/`.

**Exploratory:** `pipeline.py` and legacy modules beyond the supported protocols.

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

uv run --locked python scripts/stage_a_recover_and_baseline.py
```

The script writes a clean Parquet under `data/official/` and recomputes aggregate ATE outputs (default script output directory: `reports/stage_a_v1/`). The numerical results reported above match the aggregates in `docs/stage_a_v1/`.

### Supported holdout benchmark (verified)

```bash
uv sync --locked
uv run --locked python -m unittest tests.test_stage_b_correctness -v
uv run --locked python scripts/stage_b_holdout_benchmark.py
```

Writes aggregates and figures under `reports/holdout_v1/` (does not overwrite Stage A artifacts).

Do **not** commit raw CSV/Parquet user-level files or row-level scores.

---

## Limitations and future work

- Absolute effects are **benchmark-specific** and distorted by privacy sampling; they are not live-campaign ROI.
- Conversions are rare and the design is treatment-heavy (~85% assigned), which affects precision and modeling difficulty.
- Supported uplift comparison uses fixed logistic/Ridge learners without hyperparameter tuning or cross-fitting.
- Policy-difference CIs are conditional on fitted models (no training variability), pointwise, and not multiplicity-adjusted; non-significance ≠ equivalence.
- Score-selected subgroups can deviate from the marginal 85% treatment rate; HT with \(e=0.85\) then differs from within-selection DIM (rankings are robust in the sensitivity check).
- Cost and revenue data needed for monetary ROI are unavailable in the public release.

**Possible extensions** (out of scope for the supported results): stronger base learners, estimated propensity, cross-fitting, and richer uncertainty—without treating absolute benchmark ATEs as advertiser business truth.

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
