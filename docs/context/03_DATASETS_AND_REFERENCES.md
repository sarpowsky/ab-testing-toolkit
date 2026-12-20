# Datasets & References — A/B Testing & Experimentation Toolkit

---

## 1. Case study dataset: Cookie Cats (Tactile Games)

- **Source:** Kaggle `yufengg/cookie-cats` — `https://www.kaggle.com/datasets/yufengg/cookie-cats`
  (file `cookie_cats.csv`); mirrors exist on HuggingFace/GitHub used as fallbacks if Kaggle auth
  blocks download. Verify checksum/row count in `scripts/download_data.py`; allow local CSV path.
- **Context:** public A/B test from the mobile puzzle game *Cookie Cats* (Tactile Games). When
  players hit gate at level 30 vs level 40, the game pauses progression — does moving the gate to
  level 40 hurt retention? Dataset released as part of DataCamp's A/B testing course / Kaggle.
- **License/terms:** check Kaggle dataset page license/terms at download; educational/research use;
  cite source in README and report; do not commit raw data if license discourages redistribution
  (download script + checksum).
- **Expected shape (verify in code):**
  - 90,189 rows, one per user; columns `userid` (int), `version` (string `gate_30` / `gate_40`),
    `sum_gamerounds` (int), `retention_1` (bool), `retention_7` (bool). No missing values expected.
  - Group sizes: gate_30 ≈ 44,700, gate_40 ≈ 45,489 (sums to 90,189); expected 50/50 → chi-square
    SRM ≈ 6.9, p ≈ 0.009 (flagged at α=0.05; compute exact from data).
  - Primary outcomes: `retention_1`, `retention_7` (binary), `sum_gamerounds` (count/continuous,
    heavily right-skewed; known extreme outlier ~49,854 rounds in one user). Verify outlier count and
    run sensitivity with/without it.
- **Recommended framing:** `gate_30` = control (current), `gate_40` = treatment (moved gate later);
  decision = ship moving gate to 40 or keep at 30. Compute differences as treatment − control with
  absolute pp, relative %, 95% CI, two-proportion z-test (or Fisher exact sensitivity) and Welch
  t-test + bootstrap + Mann–Whitney for gamerounds. Multiple-testing family = 3 primary metrics,
  Holm correction (report raw + adjusted p). SRM check reported first as data-quality gate with
  interpretation caveat; recommendation logic must be driven by actual corrected results (likely
  keep gate at 30 if gate_40 reduces retention_7).
- **Power context:** at n≈90,189 (≈45k/arm), compute detectable MDE for baseline retention rates
  (~44% retention_1, ~18–19% retention_7) at α=0.05, power=0.8; compare observed effects.

## 2. Synthetic data designs (validation harness)

- **Power grid DGP:** binary: `y ~ Bernoulli(p_a)` independently per arm; continuous:
  `y ~ Normal(μ_a, σ²)` common σ. Compute n via library for target power at (p1,p2) or (δ,σ);
  simulate R trials; empirical reject rate at α (Type I under H0 p1=p2 / δ=0), power under H1, and
  CI coverage (`|estimate − truth| ≤ z_{1−α/2} SE`).
- **CUPED DGP:** pre-period covariate `X` and outcome `Y` with correlation ρ ∈ {0.3, 0.6, 0.8}:
  e.g., `X ~ Normal(0,1)`, `Y = μ + τ·T + ρ X + ε` with `ε ~ Normal(0, 1−ρ²)`; independent
  treatment assignment; verify theta variance reduction ≈ 1−ρ², unbiased effect, CI coverage.
- **Ratio metric DGP:** per-user denominator `X` (e.g., sessions ~ 1 + Poisson(λ) or lognormal);
  numerator `Y` correlated count (e.g., Poisson(θ X) or gamma mixture); arm treatment multiplies
  expected ratio; compare delta-method SE/coverage vs bootstrap.
- **Bayesian DGP:** equal-arm null and true-lift alternatives; Beta-Binomial and Normal-Normal;
  check `P(B>A)` calibration (null ~Uniform(0,1) averaged, false-positive decisions at probability
  threshold ≈ threshold), CrI coverage ≈ 1−α, expected loss direction.
- **Sequential peeking DGP:** K equally spaced looks (default 14 daily looks), information fractions
  t_k=k/K; under H0 interim z-statistics distributed as correlated normals with Cov(z_j,z_k)=√(t_j/t_k)
  (Brownian motion increments); under H1 add drift `δ√(n_k)`/`θ·√t_k` calibrated so final look has
  80% power under fixed-horizon two-sided α=0.05 z-test (e.g., drift at final `z_{0.8}+z_{0.975}`,
  interim mean = drift·t_k). Simulate cumulative z paths; Strategy A reject if any |z_k| > z_{1−α/2};
  Strategy B reject if any |z_k| > boundary_k from Lan–DeMets OBF spending. Empirical FP (H0) and
  power (H1); power cost = 0.80 − sequential power. Report SEs: sqrt(p(1−p)/R).

## 3. Statistical formulas & references

- **Power / sample size:** standard two-sample normal approximation; Fleiss/Levin/Paik for
  proportions; Statsmodels `stats.power.NormalIndPower`, `stats.power.proportion`
  (`samplesize_proportions_2indep_onetail` / `zt_ind_solve_power`) as implementation reference/cross-check.
- **Group sequential / alpha spending:** Lan & DeMets, 1983, *Discrete sequential boundaries for
  clinical trials* (Biometrika) — alpha spending functions; O'Brien & Fleming, 1979, *A multiple
  testing procedure for clinical trials* (Biometrics); Pocock, 1977. OBF-like spending:
  `α*(t) = 2(1 − Φ(z_{1−α/2}/√t))`. Boundary crossing probabilities via multivariate normal with
  correlation √(t_j/t_k) (Armitage, McPherson & Rowe, 1969 recursive integration; Jennison &
  Turnbull, *Group Sequential Methods with Applications to Clinical Trials*).
- **Peeking / optional stopping:** Johari, Pekelis, Walsh, 2017, *Always Valid Inference: Continuous
  Monitoring of A/B Tests* (Optimizely); Deng, Lu, Litz, 2016, *Concise Summarization of
  Heterogeneous Treatment Effect Using Beta Regression*? (not needed) — better: Kohavi et al., 2013
  *Online Controlled Experiments at Large Scale* (KDD) on peeking/trustworthy experiments; Kohavi,
  Tang, Xu, 2020, *Trustworthy Online Controlled Experiments* (book) — peeking, SRM, sample ratio
  mismatch.
- **CUPED:** Deng, Xu, Kohavi, Walker, 2013, *Improving the Sensitivity of Online Controlled
  Experiments by Utilizing Pre-Experiment Data* (WSDM 2013); variance reduction `1 − ρ²`.
- **Delta method / ratio metrics:** Deng, Knoblich, Lu, 2018, *Applying the Delta Method in Metric
  Analytics — A Practical and Scalable Approach for Large Scale Online Controlled Experiments*
  (KDD); Kohavi et al. book chapter on ratio metrics; per-user linearization
  `z_i = (Y_i − R X_i)/x̄`.
- **Bayesian A/B testing:** Stucchio, 2015, *Bayesian A/B Testing*; Kohavi et al. book on Bayesian
  readouts & expected loss; Beta-Binomial conjugate; Normal-Normal.
- **Multiple testing:** Holm, 1979 (Scandinavian Journal of Statistics); Benjamini & Hochberg, 1995
  (JRSS-B); Statsmodels `multipletests`.
- **SRM:** Kohavi, Tang, Xu, 2020, *Trustworthy Online Controlled Experiments* — sample ratio
  mismatch diagnostic (chi-square goodness of fit); Fabijan et al. 2019 *Diagnosing Sample Ratio
  Mismatch in Online Controlled Experiments* (KDD).
- **Cookie Cats analysis prior art:** DataCamp *A/B Testing in Python* case study / Kaggle notebooks
  — use only as context; implement independently and cite dataset/original test.

## 4. Libraries
- Core: `numpy`, `scipy`, `statsmodels`, `pandas`.
- App: `streamlit`, `matplotlib` (or plotly optional).
- Packaging/testing: `hatchling` or `setuptools`, `pytest`, `ruff`, optional `mypy`.
- Data download: `requests`/`urllib` + `hashlib`; `kaggle` CLI optional (not required at runtime);
  `huggingface_hub` optional fallback. Pin versions in `pyproject.toml`.

## 5. Assumptions ledger

| Assumption | Value / model | Source / note |
|---|---|---|
| Randomisation | Users iid; 50/50 SRM expectation checked (not assumed perfect) | Cookie Cats user-level randomisation; SRM flag reported |
| Primary metrics | retention_1, retention_7, sum_gamerounds (3-test family) | Standard Cookie Cats outcomes; Holm correction across 3 |
| Direction | treatment = gate_40, control = gate_30 | Decision: ship gate_40 only if retention non-inferior/better |
| Ratio delta method | Per-user iid, E[X]>0, large-sample normal | Delta method assumptions; bootstrap cross-check |
| CUPED | Covariate pre-treatment, pool theta; linear adjustment | Reduces variance by ≈ρ²; unbiased under randomisation |
| Sequential boundaries | Lan–DeMets OBF spending; K=14 looks; two-sided α=0.05; Brownian increments | Pre-registered in mc.yaml; report actual FP/power cost |
| Monte Carlo reps | 2,000–5,000 per cell (document exact), fixed seed | Balance precision/runtime; report SEs and tolerance |
| SRM threshold | p<0.05 flagged (report exact p), discuss | Cookie Cats p≈0.009; cautious interpretation + caveat |
| Bayesian priors | Weakly informative Beta(1,1) or Jeffreys Beta(0.5,0.5) documented; flat normal prior for means | Sensitivity optional; report prior explicitly |
