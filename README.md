# Causal Uplift Modeling on the Criteo Advertising Benchmark

Advertising teams often optimize for who is **likely to convert**. Under a limited treatment budget, the more relevant question is who is **incrementally influenced** by the intervention: users whose outcome would change because of treatment, not merely users with high baseline conversion risk.

This repository implements a causal analysis on the public **CRITEO-UPLIFTv2.1** uplift benchmark. It reports:

1. A full-population **average treatment effect (ATE)** of randomized treatment **assignment** on conversion and visit.
2. A held-out **budget-constrained targeting benchmark** comparing random allocation, conventional response modeling, and uplift meta-learners (T-Learner and X-Learner), each with linear and LightGBM base learners, under a fixed inverse-propensity evaluation protocol.

Results are benchmark rankings on privacy-processed labels. They are **not** advertiser ROI, revenue, or exposure effects.

---

## Dataset

**Release:** [CRITEO-UPLIFTv2.1](https://huggingface.co/datasets/criteo/criteo-uplift) (Diemert et al., AdKDD 2018; v2 design in [arXiv:2111.10106](https://arxiv.org/abs/2111.10106))

| Attribute | Value |
| --- | --- |
| Observations | 13,979,592 |
| Features | 12 anonymized numerical covariates (`f0`–`f11`) |
| Treatment assignment rate | ≈ 85% |
| Conversion rate | ≈ 0.292% |
| Visit rate | ≈ 4.699% |
| Outcomes | Binary `conversion`, `visit` |
| Exposure | Binary `exposure` (effective ad delivery; distinct from assignment) |

The public file aggregates advertiser incrementality tests in which a random subset of users is withheld from targeting. In v2, tests are rebalanced toward a common global treatment ratio. The intended public estimand is a **benchmark assignment effect** on the released distribution—not original live-campaign ATEs.

**Assignment vs exposure.** `treatment` records randomized eligibility / assignment. `exposure` records whether advertising was effectively delivered. Analyses here use **assignment → outcome** (intent-to-treat style on the released labels).

**Privacy processing.** Labels were subjected to non-uniform negative sampling, so original absolute advertiser incrementality cannot be recovered. Reported effects support method comparison on the released distribution; they are not dollar ROI.

Official CSV is obtained from Hugging Face, converted to Parquet without row filtering or deduplication, and stored locally under `data/official/` (gitignored). Aggregate baselines live under `docs/stage_a_v1/` and `reports/stage_a_v1/`.

---

## Average treatment effect

Under randomized assignment in the released design, the population ATE is identified by the difference in mean outcomes between assigned and control units. Standard errors use a Wald interval under individual-level Bernoulli sampling for binary outcomes.

| Outcome | Treatment rate | Control rate | Absolute effect | Relative lift | 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conversion | 0.308946% | 0.193759% | +0.115187 pp | +59.45% | [0.10845, 0.12192] |
| Visit | 4.85434% | 3.82010% | +1.03424 pp | +27.07% | [1.00556, 1.06292] |

\(N = 13{,}979{,}592\) (\(N_t = 11{,}882{,}655\), \(N_c = 2{,}096{,}937\)).

These are assignment effects on privacy-processed labels. Confidence intervals assume independent rows and a normal approximation; they do not recover original multi-test clustering beyond what v2 rebalancing already encodes in the public file.

Artifacts: `docs/stage_a_v1/baseline_results.csv`, `conversion_baseline.json`, `visit_baseline.json`.

---

## Heterogeneous effects and targeting policies

When the treatment budget is constrained, ranking by predicted conversion probability can differ from ranking by estimated conditional average treatment effect (CATE). The project evaluates seven policies:

| Policy | Score | Base learners |
| --- | --- | --- |
| Random | Analytical baseline | — |
| Response — Logistic | \(\mu_1(x)=P(Y=1\mid X=x,T=1)\) | Logistic Regression |
| T-Learner — Logistic | \(\tau(x)=\mu_1(x)-\mu_0(x)\) | Logistic Regression |
| X-Learner — Linear | \(\tau(x)=e\,\tau_0(x)+(1-e)\,\tau_1(x)\) | Logistic + Ridge |
| Response — LightGBM | \(\mu_1(x)\) | LGBMClassifier |
| T-Learner — LightGBM | \(\mu_1(x)-\mu_0(x)\) | LGBMClassifier |
| X-Learner — LightGBM | same blend as above | LGBMClassifier + LGBMRegressor |

**Response modeling** ranks by the predicted treated outcome. **T-Learner** fits separate outcome models on treated and control units. **X-Learner** reuses those outcome models, regresses imputed pseudo-effects \(D_1=Y_1-\mu_0(X_1)\) and \(D_0=\mu_1(X_0)-Y_0\), and blends with documented propensity \(e=0.85\):

\[
\tau(x)=e\,\tau_0(x)+(1-e)\,\tau_1(x).
\]

Linear configurations use Logistic Regression (`max_iter=1000`, `lbfgs`) and Ridge (\(\alpha=1\)). LightGBM uses a fixed moderate configuration (`n_estimators=200`, `learning_rate=0.05`, `num_leaves=15`, `min_child_samples=200`, `reg_lambda=5`, `lightgbm==4.6.0`) with no hyperparameter search, class weights, or holdout-based early stopping.

Comparing linear and nonlinear families tests whether limited representational capacity of logistic/Ridge learners was the main reason uplift underperformed response modeling in a preliminary linear-only experiment. The comparison does **not** isolate capacity from other model-family differences. For LightGBM, both X-Learner stages are nonlinear, so performance gaps cannot be attributed to either stage alone.

---

## Experimental design

**Principal comparison** (seven policies on one shared holdout):

| Item | Value |
| --- | --- |
| Population | Official 13,979,592-row Parquet |
| Training set | 500,000 rows (seed 42) |
| Evaluation holdout | 2,000,000 rows (seed 43), disjoint from train and from a preliminary 2M evaluation sample |
| Features | `f0`–`f11` only (`treatment`, `exposure`, outcomes excluded) |
| Outcomes | `conversion` and `visit`, evaluated independently |
| Budgets | 10%, 20%, 30% |
| Primary metric | Horvitz–Thompson IPW with constant \(e=0.85\) |
| Tie-breaking | Descending score; row index only for ties |

\[
Z_i=\frac{T_i Y_i}{e}-\frac{(1-T_i)Y_i}{1-e},\qquad
G(\pi_k)=\frac1n\sum_i \pi_k(X_i)\,Z_i.
\]

Analytical random value at budget \(k\) is \(k\cdot\overline{Z}\). Policies are compared at equal selected-set sizes. Cumulative incremental-value curves and **incrementality capture** \(C(k)=G(k)/G(1)\) summarize how much of the estimated full-population incrementality is obtained under restricted budgets (benchmark IPW scale; not advertiser ROI). Values are not clipped to \([0,1]\).

Paired 95% CIs use per-observation contributions \((\pi_a-\pi_b)Z\) (vs random: \(kZ\)). Intervals are **conditional on fitted models and realized selection masks**, pointwise, and not multiplicity-adjusted. Non-significance does not imply equivalence. Area-vs-random rankings are descriptive.

**Propensity sensitivity (descriptive).** Marginal treatment prevalence is ≈85%, but score-selected strata show higher empirical treatment rates. Primary metrics remain HT with \(e=0.85\). A normalized alternative \(G=k\cdot\mathrm{DIM}_{\mathrm{selected}}\) is reported for sensitivity; it does not prove absence of residual \(T\)–\(X\) dependence and does not by itself remove confounding.

A preliminary linear-only holdout (same train seed; separate 2M evaluation sample) motivated the nonlinear comparison. Metrics from different holdouts are not paired.

Artifacts: `reports/holdout_nonlinear_v1/` (principal); preliminary linear run in `reports/holdout_v1/`.

---

## Experimental results

Primary numbers below are **point estimates** of HT policy value on the seven-policy holdout. “Supported” refers to paired HT contrasts whose 95% CIs exclude zero under the assumptions above. Normalized comparisons are **descriptive**.

### Conversion @ 20% budget (HT, \(e=0.85\))

| Policy | \(G\) per eligible | Gain vs random |
| --- | ---: | ---: |
| Response — LightGBM | **0.001152** | +0.000905 (supported) |
| X-Learner — Linear | 0.001117 | +0.000870 (supported) |
| Response — Logistic | 0.001109 | +0.000861 (supported) |
| T-Learner — Logistic | 0.000970 | +0.000723 (supported) |
| X-Learner — LightGBM | 0.000925 | +0.000678 (supported) |
| T-Learner — LightGBM | 0.000863 | +0.000616 (supported) |
| Random | 0.000247 | — |

At 20%, Response–LightGBM captures about 93% of estimated full-population IPW incrementality (\(C(0.2)\approx0.93\)); random would capture 20% by construction.

**Supported family / strategy contrasts (conversion, 20%):**

- Response LightGBM beats Response Logistic.
- Within LightGBM, response beats both T- and X-Learners.
- LightGBM T- and X-Learners are worse than their linear counterparts.
- X vs T within LightGBM is inconclusive.

### Visit @ 20% budget (HT, \(e=0.85\))

| Policy | \(G\) per eligible | Gain vs random |
| --- | ---: | ---: |
| Response — LightGBM | **0.010192** | +0.008003 (supported) |
| X-Learner — Linear | 0.010041 | +0.007852 (supported) |
| Response — Logistic | 0.009944 | +0.007755 (supported) |
| T-Learner — LightGBM | 0.009265 | +0.007076 (supported) |
| X-Learner — LightGBM | 0.009188 | +0.006999 (supported) |
| T-Learner — Logistic | 0.008556 | +0.006367 (supported) |
| Random | 0.002189 | — |

**Supported family / strategy contrasts (visit, 20%):**

- Response LightGBM beats Response Logistic; T-Learner LightGBM beats T-Learner Logistic.
- X-Learner LightGBM is worse than the linear X-Learner.
- Within LightGBM, response beats both uplift learners; X vs T is inconclusive.

### Cross-cutting findings

- All scored policies beat analytical random targeting on both outcomes at 10–30%.
- Conventional response modeling remains highly competitive; beating random is not enough to justify uplift over a strong response baseline.
- LightGBM **improves response modeling** but does **not systematically improve** uplift-based targeting under the frozen configurations.
- The nonlinear X-Learner **underperforms** its linear counterpart on both outcomes.
- Absolute HT gains shrink under the normalized estimator; qualitative rankings are largely stable, with some mid-rank reordering (descriptive only).

No policy is claimed to be universally superior. Results are specific to this benchmark, split, and fixed model configurations.

**Principal figures**

- [`reports/holdout_nonlinear_v1/conversion/fig_cumulative_incremental.png`](reports/holdout_nonlinear_v1/conversion/fig_cumulative_incremental.png)
- [`reports/holdout_nonlinear_v1/conversion/fig_contrasts_family_budget20.png`](reports/holdout_nonlinear_v1/conversion/fig_contrasts_family_budget20.png)
- [`reports/holdout_nonlinear_v1/conversion/fig_contrasts_lgbm_strategy_budget20.png`](reports/holdout_nonlinear_v1/conversion/fig_contrasts_lgbm_strategy_budget20.png)
- [`reports/holdout_nonlinear_v1/visit/fig_cumulative_incremental.png`](reports/holdout_nonlinear_v1/visit/fig_cumulative_incremental.png)
- [`reports/holdout_nonlinear_v1/visit/fig_contrasts_family_budget20.png`](reports/holdout_nonlinear_v1/visit/fig_contrasts_family_budget20.png)
- [`reports/holdout_nonlinear_v1/conversion/fig_incrementality_capture.png`](reports/holdout_nonlinear_v1/conversion/fig_incrementality_capture.png)

Narrative reports: `docs/stage_b1_nonlinear_benchmark_report.md` (principal), `docs/stage_b_holdout_report.md` (preliminary linear).

---

## Methodological limitations

- **Benchmark-scale estimand.** Effects are on privacy-processed labels under assignment; not exposure effects, campaign ROI, or revenue.
- **Propensity.** Marginal treatment rate ≈85%, but score-selected strata show \(e_{\mathrm{emp}}>0.85\). Constant conditional propensity \(e(x)=0.85\) is **not** established. HT with fixed \(e\) remains the primary continuity metric.
- **Normalized sensitivity.** \(k\cdot\mathrm{DIM}_{\mathrm{selected}}\) is descriptive. It does not resolve confounding if treatment remains associated with features inside the selected set, and statistical uncertainty for those contrasts was not re-derived.
- **Rare conversions.** Control-arm positives in the 500k training sample are scarce (\(\approx 138\)), which limits CATE estimation for conversion.
- **Fixed learners.** No hyperparameter optimization, cross-fitting, or class rebalancing. LightGBM vs linear differences confound capacity with other model-family properties.
- **Uncertainty.** Paired CIs omit training/refitting variability; they are pointwise and unadjusted for multiple comparisons. They do not account for bias from misspecified identification assumptions.
- **Capture curves.** \(C(k)\) is estimated full-population IPW incrementality under the protocol—not realized advertiser impact.

---

## Future work

Completed work stops at the validated ATE baseline and the seven-policy holdout benchmark above. Scientifically motivated extensions (not implemented here) include:

- Conditional propensity estimation and doubly robust policy evaluation
- Alternative CATE estimators (e.g., R-/DR-learners, causal forests)
- Sample-efficiency / learning-curve analysis under rare outcomes
- Principled regularization and tuning without leaking the evaluation holdout
- Prospective randomized evaluation of selected targeting policies

---

## Reproducibility

### Environment

Dependencies are managed with [`uv`](https://github.com/astral-sh/uv) (`pyproject.toml` + `uv.lock`; `tool.uv.package = false`). Python **3.12**; single project-local `.venv`.

```bash
uv sync --locked
source .venv/bin/activate   # optional
```

Pinned stack includes `pandas==2.3.3`, `pyarrow==14.0`, `numpy==1.26`, `scikit-learn==1.7.2`, `lightgbm==4.6.0`, `matplotlib==3.8`, `scipy==1.15.3`, and related packages in the lockfile.

### Data preparation and population ATE

```bash
uv sync --locked

mkdir -p data/official
curl -L --fail -o data/official/criteo-research-uplift-v2.1.csv.gz \
  "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"

# Expected SHA256:
# 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc
shasum -a 256 data/official/criteo-research-uplift-v2.1.csv.gz

uv run --locked python scripts/stage_a_recover_and_baseline.py
```

### Targeting benchmark (principal)

```bash
uv sync --locked
uv run --locked python -m unittest tests.test_stage_b_correctness tests.test_stage_b1_correctness -v
uv run --locked python scripts/stage_b1_nonlinear_benchmark.py
```

Writes aggregates and figures under `reports/holdout_nonlinear_v1/`.

### Preliminary linear holdout (optional)

```bash
uv run --locked python scripts/stage_b_holdout_benchmark.py
# optional descriptive sensitivity:
uv run --locked python scripts/stage_b_propensity_sensitivity.py
```

Do **not** commit raw user-level CSV/Parquet files or row-level scores.

### Repository structure

```
├── data/official/                 # Local gz + Parquet (gitignored binaries)
├── docs/
│   ├── stage_a_v1/                # Aggregate ATE + provenance
│   ├── stage_b_holdout_report.md  # Preliminary linear holdout narrative
│   └── stage_b1_nonlinear_benchmark_report.md
├── reports/
│   ├── stage_a_v1/
│   ├── holdout_v1/                # Preliminary linear aggregates + sensitivity
│   └── holdout_nonlinear_v1/      # Principal seven-policy aggregates + figures
├── scripts/
│   ├── stage_a_recover_and_baseline.py
│   ├── stage_b_holdout_benchmark.py
│   ├── stage_b_propensity_sensitivity.py
│   └── stage_b1_nonlinear_benchmark.py
├── src/estimation/holdout.py      # Splits, learners, IPW metrics, CIs
├── tests/
│   ├── test_stage_b_correctness.py
│   └── test_stage_b1_correctness.py
├── pipeline.py                    # Exploratory CLI (not the supported holdout path)
├── pyproject.toml
├── uv.lock
└── README.md
```

**Supported:** population ATE scripts/artifacts; seven-policy holdout (`scripts/stage_b1_nonlinear_benchmark.py`, `reports/holdout_nonlinear_v1/`).  
**Exploratory:** `pipeline.py` and legacy modules beyond the validated protocols.

---

## References

1. Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift Modeling*. AdKDD 2018. [PDF](http://papers.adkdd.org/2018/papers/adkdd18-diemert-large-scale.pdf)

2. Diemert, E., et al. (2021). *A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling*. [arXiv:2111.10106](https://arxiv.org/abs/2111.10106)

3. Dataset: [Hugging Face — `criteo/criteo-uplift`](https://huggingface.co/datasets/criteo/criteo-uplift)

4. Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*, 116(10), 4156–4165. [doi:10.1073/pnas.1804597116](https://doi.org/10.1073/pnas.1804597116)

```bibtex
@inproceedings{Diemert2018,
  author    = {Diemert, Eustache and Betlei, Artem and Renaudin, Christophe and Amini, Massih-Reza},
  title     = {A Large Scale Benchmark for Uplift Modeling},
  booktitle = {Proceedings of the AdKDD and TargetAd Workshop, KDD},
  year      = {2018}
}
```
