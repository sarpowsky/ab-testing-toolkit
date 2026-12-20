# Architecture — A/B Testing & Experimentation Toolkit

> Companion to `00_PROJECT_INSTRUCTIONS.md`: package API, statistical formulas, validation harness,
> case study pipeline, Streamlit app, output artifacts.

---

## 1. System overview

```
experimentkit (installable library)
  ├── power.py          sample size / power / MDE (binary & continuous)
  ├── sequential.py     alpha spending (OBF/Pocock), group-sequential boundaries, analyze_interim
  ├── cuped.py          theta, adjusted outcome, variance reduction, effect/CI
  ├── ratio.py          delta-method ratio metric inference
  ├── bayesian.py       Beta-Binomial & Normal-Normal readouts, P(B>A), expected loss
  ├── multiplicity.py   Holm / Bonferroni / BH
  ├── srm.py            sample ratio mismatch chi-square
  └── stats.py          shared two-proportion/two-sample helpers, CIs, bootstrap

validation/monte_carlo.py ──► results/mc_validation.json (+ figures)
cases/cookie_cats/        ──► results/cookie_cats.json + figures + reports/cookie_cats_report.md
app/streamlit_app.py      ──► interactive UI using the library + saved/precomputed validations
scripts/build_report.py   ──► reports/REPORT.md from JSON
```

## 2. Repository layout

```
ab-testing-toolkit/
├── configs/{mc.yaml, cookie_cats.yaml}
├── src/experimentkit/
│   ├── __init__.py             # public API exports + __version__
│   ├── power.py
│   ├── sequential.py
│   ├── cuped.py
│   ├── ratio.py
│   ├── bayesian.py
│   ├── multiplicity.py
│   ├── srm.py
│   └── stats.py
├── validation/monte_carlo.py
├── cases/cookie_cats/
│   ├── __init__.py
│   ├── data.py                 # download/verify/load cookie_cats.csv
│   ├── analyze.py              # SRM, metrics, Holm, power, charts data, recommendation inputs
│   └── report.py               # renders reports/cookie_cats_report.md + figures
├── app/streamlit_app.py
├── scripts/
│   ├── download_data.py
│   ├── run_validation.py
│   ├── run_cookie_cats.py
│   └── build_report.py
├── data/                       # gitignored raw csv; checksum in data/manifest.json
├── figures/
├── results/{summary.json, mc_validation.json, cookie_cats.json}
├── reports/{REPORT.md, cookie_cats_report.md}
├── docs/{context/, cv-alignment.md, next-steps.md, img/}
├── tests/
├── Makefile
├── pyproject.toml
└── README.md
```

## 3. Library API & formulas (implement + docstring each)

### 3.1 Power (`power.py`)
- `power_two_proportions(p1, p2=None, mde=None, alpha=0.05, power=0.8, ratio=1.0,
  alternative='two-sided')` — solve n per control arm via normal approximation
  (Fleiss/Statsmodels `NormalIndPower`/`samplesize_proportions_2indep_onetail` or standard pooled/
  unpooled formula; document formula; for equal allocation `n ≈ (z_{1-α/2}√(2p̄(1−p̄)) +
  z_{power}√(p1(1−p1)+p2(1−p2)))² / (p1−p2)²`). Return dict/dataclass: `n_per_arm`, `n_total`,
  `achieved_power`, `mde` (given n), `baseline_rate`, etc.
- `power_two_means(delta, sigma, alpha=0.05, power=0.8, ratio=1.0)` — `n ≈ (z_{1-α/2}+z_power)²
  (1+1/ratio) σ²/δ²`; return n per arm, achieved power, MDE for n.
- `min_detectable_effect_proportion(...)`, `min_detectable_effect_mean(...)`.
- `n_for_power` core search; tests compare Statsmodels `NormalIndPower`/`GofChisquarePower` within
  1–2 subjects.
- Optional `simulate_power(...)` helper for empirical check.

### 3.2 Sequential testing & alpha spending (`sequential.py`)
- Spending functions (two-sided α):
  - **O'Brien–Fleming-like (Lan–DeMets):** `α*(t) = 2 * (1 − Φ(z_{1−α/2} / √t))` for t∈(0,1],
    cumulative spend; at t=1 equals α.
  - **Pocock-like (Lan–DeMets):** `α*(t) = α * ln(1 + (e−1)t)`.
- `sequential_boundaries(n_looks, alpha=0.05, spending='obf', t=None)` — compute nominal two-sided
  p-value / z boundaries at each look satisfying cumulative crossing probability ≤ α under H0 with
  independent increments (information fractions t_k equally spaced). Implement numerically using
  multivariate normal (`scipy.stats.multivariate_normal.cdf` with correlation
  `ρ_jk = √(t_j/t_k)`) recursive integration (Armitage-McPherson-Rowe) or root finding on
  boundary constant / simulation fallback; verify by simulation calibration (type I ≈ α).
  Return boundaries in z and nominal p, alpha spent increments.
- `analyze_interim(z_stat or effect/se, look_index, schedule)` → `reject`, `boundary_z`,
  nominal p; `alpha_spent(t)`.
- `peeking_false_positive_rate(...)` convenience or in validation.
- Unit tests: boundary ordering (OBF early boundary much stricter than final; final ≈ z_{1−α/2}/...),
  `alpha_spent(1)=α`, simulation sanity on small look count.

### 3.3 CUPED (`cuped.py`)
- `cuped_theta(covariate, outcome)` = `Cov(X,Y)/Var(X)` (sample, ddof=1); optional vectorized per
  arm/pooled pre-period convention: theta estimated on pooled/control pre-period data (no treatment
  leakage); document using pooled data with treatment adjustment or control-only sensitivity.
- `cuped_adjust(outcome, covariate, theta=None)` → `Y_adj = Y − θ(X − X̄)` (X̄ overall mean).
- `cuped_test(treatment, outcome, covariate, alpha=0.05)` → theta, variance_reduction_pct
  (`≈ 1 − Var(Y_adj)/Var(Y)` or `1−ρ²`), effect estimate on adjusted outcome, SE, CI, z/p for
  two-proportion? CUPED primarily continuous; for binary outcome, linear adjustment on outcome still
  valid; provide `metric_type` note.
- Tests: synthetic correlated normal → estimated theta ≈ true, variance reduction ≈ 1−ρ²;
  treatment effect unbiased under randomisation with covariate; CI coverage via small simulation.

### 3.4 Ratio metrics delta method (`ratio.py`)
- Ratio metric per user `R = Σ Y_i / Σ X_i` (e.g., clicks/sessions, revenue/visitors; X_i>0,
  delta method requires E[X]>0).
- For arm a with n users, means `x̄, ȳ`, variances `s_x², s_y²`, covariance `s_xy`:
  `R̂ = ȳ / x̄`;
  `Var(R̂) ≈ (1 / (n · x̄²)) [ s_y² + R̂² s_x² − 2 R̂ s_xy ]` (sample variance/covariance, ddof=1).
  Alternatively linearized per-user value `z_i = (Y_i − R̂ X_i)/x̄`; `Var(R̂)=Var(z)/n` (equivalent
  asymptotically; implement formula and cross-check against per-user linearization/bootstrap).
- `delta_method_ratio(y, x)` → estimate, se, CI, n; `ratio_ab_test(y_t, x_t, y_c, x_c, alpha=0.05)`
  → diff, SE of diff (sum variances), z, p, CI, relative lift.
- Tests: compare to bootstrap on synthetic skewed data within tolerance; degenerate edge cases
  (zero variance x, small n warning).

### 3.5 Bayesian readouts (`bayesian.py`)
- Binary: `bayes_binary(successes_t, trials_t, successes_c, trials_c, prior_a=1, prior_b=1, alpha=0.05)`
  → Beta posteriors params, posterior means, `p_treat_better = P(p_t > p_c)` (exact integral closed
  form or numerical), expected loss `EL = E[max(p_c − p_t, 0)]` and `E[max(p_t − p_c, 0)]`,
  equal-tailed CrI for lift/absolute diff (Monte Carlo sampling fixed seed or exact integration),
  relative lift posterior summary.
- Continuous: `bayes_normal(y_t, y_c, prior_mu=0, prior_sd=..., alpha=0.05)` or Bayesian t-test
  approximation (normal-inverse-gamma conjugate) → posterior for diff, P(B>A), expected loss, CrI.
- `recommend(ship_prob, expected_loss, threshold)` helper optional.
- Tests: calibration via simulation (P(B>A) uniform under equal arms / coverage of CrI ≈ 1−α),
  Beta-Binomial closed-form P(B>A) matches MC sampling, expected loss correct for simple case.

### 3.6 Multiplicity & SRM
- `holm(p_values, alpha=0.05)`, `benjamini_hochberg`, `bonferroni` → adjusted p-values, reject
  booleans (match `statsmodels.stats.multitest.multipletests` in tests).
- `srm_check(counts, expected_ratios=None, alpha=0.01)` → observed/expected, chi-square statistic,
  dof, p-value, `srm_detected = p < alpha` (default α=0.01 for SRM flag? Use α=0.05 for main report
  with p reported; document threshold; Cookie Cats p≈0.009 flagged under 0.05). Return expected
  counts, relative differences.

### 3.7 Stats helpers (`stats.py`)
- `two_proportion_test(x_t, n_t, x_c, n_c, alpha=0.05)` → rates, diff (pp), pooled z-test p,
  unpooled SE CI (Wald/Newcombe; document), relative lift CI.
- `two_sample_mean_test(y_t, y_c, alpha=0.05, equal_var=False)` → Welch t-test, diff, SE, CI,
  Mann-Whitney optional, bootstrap CI helper.
- `bootstrap_ci(stat_fn, data, reps=2000, seed=42)`.
- `power_for_observed(...)` wrappers.

## 4. Monte Carlo validation harness (`validation/monte_carlo.py`)

Config `configs/mc.yaml`; full run `make validate` writes `results/mc_validation.json`; fast CI
subset with fewer reps. Each experiment saves grid parameters, reps, seed, estimator, empirical
metric, SE, tolerance, pass flag.

1. **Power / Type I / CI coverage grid (fixed horizon):**
   - α ∈ {0.01, 0.05, 0.10}; target power ∈ {0.5, 0.8, 0.9}; metric types: binary (baseline rates
     {0.02, 0.05, 0.20}, relative effects e.g. +5%, +10%, +20% calibrated to target power), continuous
     (delta/σ ∈ {0.05, 0.1, 0.2}).
   - For each cell: compute required n via library power; run R reps (e.g., 2,000–5,000; full grid
     sized to be feasible — document actual reps per cell) of two-arm trials; compute empirical
     Type I error (using null setting / p<α rate, for power cells report achieved power & CI coverage
     of 95% CIs). PASS criteria: |empirical α − α| ≤ ~2–3 Monte Carlo SE (or ±0.01), |achieved power
     − target| ≤ 0.02–0.03, |CI coverage − (1−α)| ≤ 0.01–0.02. Save table for report.
2. **Estimator-specific validation:**
   - CUPED: correlated pre/post (ρ∈{0.3,0.6,0.8}); check Type I ~α, power improvement vs unadjusted,
     variance reduction matches 1−ρ², CI coverage ~1−α.
   - Delta-method ratio: skewed counts (Poisson/negative binomial numerator, sessions denominator
     correlated); compare SE/CI coverage to bootstrap reference; Type I nominal.
   - Bayesian: simulate equal-arm null/alternative across grid; check P(B>A) calibration (null
     ~uniform / mean ≈0.5), CrI coverage ≈ 1−α, expected loss decreases with more data.
3. **Sequential peeking experiment (headline CV c):**
   - Horizon: K=14 daily looks (equally spaced information fractions t_k = k/14, k=1..14), two-sided
     α=0.05, continuous normal endpoint (or binary; document; continuous clean and fast), n_total
     calibrated to fixed-horizon 80% power at a chosen MDE (e.g., d=0.1σ or 0.2σ). Simulate R=5,000
     trials (or more), generating interim z-statistics from Brownian motion/independent increments
     (or directly cumulative sample means) with exact correlation √(t_j/t_k).
   - Strategy A — **always-peek / naive repeated testing:** reject at first look with two-sided
     p<0.05; empirical false-positive rate under H0 (target ≈ **18%** vs nominal 5%).
   - Strategy B — **O'Brien–Fleming alpha spending** (Lan–DeMets boundaries from `sequential.py`):
     reject if any look crosses boundary; empirical FWER under H0 should be ≤ ~5% (≈ nominal);
     under H1 compute achieved power and **power cost = fixed-horizon power (80%) − sequential
     power** (target ≈ **6 pp**, i.e., ~74%). Report both with SE.
   - Save all numbers + config in `results/mc_validation.json` under `sequential_peeking`.
   - Note: if actual peeking FP lands e.g. 15–21% or power cost 4–8 pp, that's fine scientifically;
     report honestly and flag in `docs/cv-alignment.md` (do not fish configs).

## 5. Cookie Cats case study (`cases/cookie_cats/`)

### Dataset
- **Kaggle:** `yufengg/cookie-cats` — `cookie_cats.csv` (Tactile Games mobile puzzle game A/B test).
  Mirror: HuggingFace/Kaggle copies; download script verifies columns + row count; check license/terms
  and cite source in README/report.
- **Columns:** `userid` (int), `version` ∈ {`gate_30`, `gate_40`} (control vs treatment: gate moved
  from level 30 to level 40), `sum_gamerounds` (int, rounds played in first 14 days),
  `retention_1` (bool), `retention_7` (bool). **90,189 users**; group counts roughly 44,700 vs 45,489
  (verify in code).
- **Data quality checks:** row count, unique userid, missing values, dtype, duplicates, group
  counts, outcome ranges, extreme `sum_gamerounds` outlier(s) flagged & sensitivity run with and
  without outlier (e.g., max ~49,854 rounds).

### Analysis pipeline (`analyze.py` → `results/cookie_cats.json`)
1. **SRM check:** expected 50/50; chi-square goodness of fit; report observed counts, expected,
   relative difference, chi2, p-value; flag imbalance (expected p≈0.009 < 0.05 — compute exact).
   Discuss implication carefully: SRM flag warrants caution; quantify how tiny absolute imbalance
   is (~0.4pp of total) and note recommendation caveat / sensitivity; do not ignore it.
2. **Primary metrics:** retention_1, retention_7 (binary), sum_gamerounds (continuous; skewed).
   For each: arm means/rates, absolute diff (treatment gate_40 − control gate_30 or vice versa —
   define direction clearly; recommend keeping gate at 30 if gate_40 reduces retention), relative
   lift, z-test/t-test p-value, 95% CI, power/MDE context at observed n. For sum_gamerounds:
   Welch t-test + bootstrap CI + Mann-Whitney robustness check with/without extreme outlier.
3. **Multiple-testing correction:** apply Holm across the 3 primary metrics (family of 3); report
   raw and Holm-adjusted p-values + reject flags; optionally BH sensitivity. Make conclusion based
   on corrected results.
4. **Sensitivity / robustness:** SRM-adjusted interpretation, outlier exclusion, retention subgroup/
   early vs late? (no time variable beyond retention; keep to outlier + SRM + CUPED-like? not
   applicable). Power analysis: what MDE was detectable at n≈90k for retention rates; observed effect
   vs detectable threshold.
5. **Recommendation:** evidence-based ship decision. Expected outcome: gate_40 (moving gate to 40)
   reduces retention (likely significant on retention_7, possibly retention_1), so recommend
   **do not ship gate_40 / keep gate at 30**; state SRM caveat and request rerun/validation if
   needed. Generate recommendation text from actual results (template with numbers) rather than
   hard-coding conclusion blindly; but logic rule can encode "ship only if primary retention metrics
   are non-inferior/significantly better after Holm correction".
6. **Artifacts:** `figures/cookie_cats_retention_ci.png` (bar with 95% CIs), `figures/cookie_cats_gamerounds_dist.png`
   (log-scale/histogram or ECDF), `figures/cookie_cats_srm.png`, `figures/cookie_cats_power.png`,
   `reports/cookie_cats_report.md` (executive summary, data quality, SRM, results tables, multiplicity,
   recommendation, limitations). Include readout suitable for stakeholders (plain language + table).

## 6. Streamlit app (`app/streamlit_app.py`)

Single multi-tab/radio app using `experimentkit`; launched `make app` / `streamlit run`. Tabs:
1. **Power & MDE:** choose metric type, baseline, MDE, α, power → n, achieved power, chart.
2. **Sequential monitoring demo:** show precomputed peeking simulation (always-peek vs OBF) and
   alpha-spending boundaries chart; interactive K/α updates from library (fast).
3. **CUPED:** upload/generate synthetic or demo data; choose covariate; show theta, variance
   reduction, adjusted vs unadjusted effect/CI.
4. **Ratio metric:** paste summary stats or demo data; delta method estimate/CI.
5. **Bayesian readout:** inputs successes/trials or means/sds; posterior P(B>A), expected loss, CrI,
   plot posteriors.
6. **Multiplicity & SRM:** paste p-values/counts → Holm table / SRM result.
7. **Cookie Cats case study:** show saved results + charts + recommendation summary (read from
   results JSON) so app doesn't need recomputation; optional rerun button.
Keep code modular, cache data with `@st.cache_data`; test import/smoke manually; screenshots
`docs/img/*.png`.

## 7. Results schema (`results/summary.json`)

```json
{
  "run": {"git_sha": "...", "timestamp": "...", "seed": 42},
  "library": {"version": "...", "installable": true, "modules": [...]},
  "mc_validation": {
    "config": {"reps": 0, "seed": 42, "grid": {...}},
    "power_grid": [{"metric":"binary","alpha":0.05,"target_power":0.8,"n":0,
                    "type1_error":0.0,"achieved_power":0.0,"ci_coverage":0.0}],
    "cuped": {...}, "ratio": {...}, "bayesian": {...},
    "sequential_peeking": {"looks": 14, "alpha": 0.05, "reps": 5000,
                           "nominal_fp": 0.05, "always_peek_fp": 0.18,
                           "obf_fwer": 0.05, "fixed_power": 0.80,
                           "sequential_power": 0.74, "power_cost_pp": 6.0, "se": {...}}
  },
  "cookie_cats": {
    "rows": 90189, "groups": {"gate_30": 0, "gate_40": 0},
    "srm": {"chi2": 0.0, "p_value": 0.0, "detected": true},
    "metrics": {"retention_1": {"rate_control": 0.0, "rate_treatment": 0.0, "diff": 0.0,
                                "p_raw": 0.0, "p_holm": 0.0, "ci": [0,0]},
                "retention_7": {...}, "sum_gamerounds": {...}},
    "recommendation": "text", "caveats": ["..."]
  },
  "alignment": {"targets_met": [...], "divergences": [...]}
}
```

## 8. Key decisions to defend

| Decision | Choice | Why |
|---|---|---|
| Library first | Installable `experimentkit` package | Reusable, testable; app + case study dogfood same code |
| Sequential method | Lan–DeMets O'Brien–Fleming alpha spending + numerical boundaries | Standard group-sequential approach; controls FWER; compare vs naive peeking |
| Validation | Monte Carlo parameter grid + SEs + pre-registered config | Shows estimators are calibrated, not just formula-copied |
| Ratio inference | Delta method using per-user covariance | Correct for ratio metrics (not naive per-user ratio); linearization equivalence checked |
| Bayesian | Conjugate Beta-Binomial / Normal-Normal readouts with P(B>A) & expected loss | Decision-friendly complement to frequentist tests |
| Case study | Cookie Cats public dataset (90,189 users) | Real mobile-game A/B test; SRM and retention effects make a nuanced readout |
| SRM | Chi-square check flagged & discussed, not hidden | Mature experimentation practice; caveat included in recommendation |
| Multiplicity | Holm across 3 metrics (primary), BH sensitivity | Controls family-wise error conservatively; standard for small metric families |
