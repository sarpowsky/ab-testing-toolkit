# 5-Minute Demo Script — `experimentkit`

A tight walkthrough for an interview or portfolio presentation. Numbers quoted below come
from `results/summary.json`; open that file, `reports/REPORT.md`, `reports/cookie_cats_report.md`
or `docs/cv-alignment.md` to show them live. Run `make app` for the interactive demo.

---

## 0:00–0:40 — What this is

- Installable Python 3.12 package `experimentkit` (src layout, typed dataclasses, formula +
  assumptions + references in docstrings, pytest/ruff/CI/Makefile).
- Covers the full experimentation toolkit: **power/sample size**, **sequential testing with
  Lan–DeMets alpha spending**, **CUPED**, **delta-method ratio metrics**, **Bayesian
  readouts**, **multiple-testing correction** and **SRM checks**.
- Everything is **validated by Monte Carlo simulation** (pre-registered `configs/mc.yaml`)
  and applied to the public **Cookie Cats 90,189-user** mobile game A/B test, with a
  7-tab Streamlit app dogfooding the same library.

## 0:40–1:45 — Peeking inflation and O'Brien–Fleming alpha spending

- **Mechanism (explain without notes):** If you test at a fixed two-sided 5% threshold at
  every interim look, each look gives the running estimate a new chance to cross the same
  boundary. Under H0, the z-statistic process follows a Brownian motion in information time
  (`Cov(Z_j, Z_k) = sqrt(t_j / t_k)`), so the probability of ever crossing a fixed
  `z = 1.96` rises with the number of looks. With `K = 14` equally spaced looks it reaches
  about **21.8%** (library analytic; our 5,000-path simulation measured **21.28% ± 0.58%**).
  For `K = 8` looks it is about 18%.
- **Alpha spending boundary (explain without notes):** Lan–DeMets fixes a cumulative
  spending function `α*(t)` ahead of time (O'Brien–Fleming-like
  `α*(t) = 2(1 − Φ(z_{1−α/2}/√t))`), then derives boundaries `b_k` so that the probability
  of ever crossing `|Z_k| ≥ b_k` by look `k` equals `α*(t_k)`. Early boundaries are very
  strict (first look `z = 7.33`), final boundary is only slightly above 1.96 (`z = 2.145`).
  Crossing probability is computed deterministically by recursive numerical integration
  of the MVN/Brownian transition.
- **Measured result:** **OBF FWER = 5.04% ± 0.31%** (calibrated) with **sequential power =
  78.24% ± 0.58%** vs the 80% fixed-horizon target → **power cost = 1.76 ± 0.58 pp**
  (paired empirical 2.18 ± 0.33 pp).
- **Honesty note:** The CV line targets were 18% peeking FP and 6 pp power cost. Under the
  pre-registered K=14 design the actuals are ~21% and ~2 pp; we did not tune parameters to
  hit the targets. See `docs/cv-alignment.md` for target vs measured vs delta vs reason and
  recommended CV wording. Show `figures/mc_peeking.png` and tap the Streamlit sequential
  tab slider.

## 1:45–2:45 — Estimators and validation (CUPED, ratio, Bayesian)

- **CUPED math (explain without notes):** with a pre-treatment covariate `X` and outcome
  `Y`, `θ = Cov(X,Y)/Var(X)` and `Y_adj = Y − θ(X − X̄)`. Because `X` is pre-treatment,
  randomisation keeps the adjusted treatment effect unbiased, while the variance drops by
  a fraction `ρ²` (remaining variance ratio `1 − ρ²`). Measured at ρ = 0.3/0.6/0.8:
  variance reduction 8.93% / 35.82% / 63.39% vs ρ² = 9% / 36% / 64%; Type I 0.045–0.056;
  CI coverage 93.9–95.8%; power at ρ=0.8 rises 70.8% → 98.8%.
- **Delta method formula for ratio (explain without notes):** for a per-user ratio
  `R = ΣY / ΣX`, linearise around the means:
  `Var(R̂) ≈ (s_y² + R̂² s_x² − 2 R̂ s_xy) / (n x̄²)`, equivalently the variance of
  `z_i = (Y_i − R̂ X_i)/x̄` divided by `n`. Across arms
  `SE(Δ) = sqrt(Var(R̂_t) + Var(R̂_c))`, with a z-test and log-ratio CI for relative lift.
  Validation on skewed counts: null Type I 0.045 ± 0.0066, coverage 0.955, bootstrap SE /
  delta SE = 0.9984.
- **Bayesian expected loss vs p-value (explain without notes):** a p-value says how
  surprising the data are under a point null; a Bayesian readout gives the full posterior
  probability `P(treat > control)` and **expected loss** = `E[max(control − treatment, 0)]`
  if we ship treatment (and the reverse if we keep control) — a decision-theoretic quantity
  in metric units. Beta–Binomial uses exact quadrature for `P(p_t > p_c)` and expected
  loss, plus equal-tailed CrIs; Normal–Normal uses conjugate posterior for means. Measured
  null calibration: `P(B>A)` mean 0.506 (binary) / 0.475 (continuous), CrI coverage 0.950 /
  0.934, threshold-0.95 false-decision rate ~5%; expected loss shrinks 12× from n=200 to
  n=2000 (0.0144 → 0.0012).

## 2:45–3:50 — Cookie Cats case study readout

- **Why SRM matters (explain without notes):** a Sample Ratio Mismatch check tests observed
  arm counts against the intended allocation with a chi-square goodness-of-fit test. A
  significant mismatch is a data-quality red flag (assignment/logging bug, bot filtering,
  trigger differences) that can bias even a randomised comparison; you report it, quantify
  it, and caveat conclusions rather than hide it.
- **Data:** 90,189 users, `gate_30` control 44,700 vs `gate_40` treatment 45,489; SRM
  χ² = 6.902, **p = 0.00861** → flagged; max arm-share deviation only 0.437 pp. CSV
  validated + SHA-256 verified; raw data gitignored.
- **Results (treatment − control):**
  - `retention_7`: 19.02% → 18.20%, **−0.82 pp** (95% CI [−1.33, −0.31]), raw p = 0.0016,
    **Holm p = 0.0047** → significant harm.
  - `retention_1`: 44.82% → 44.23%, −0.59 pp, raw p = 0.0744, Holm p = 0.1488 → not
    significant.
  - `sum_gamerounds`: 52.456 vs 51.299 rounds, −1.157 (Welch p = 0.3759; Mann–Whitney
    p = 0.0502; excluding the single 49,854-round outlier: −0.043, p = 0.9495).
- **What Cookie Cats implies (explain without notes):** moving the gate later to level 40
  hurts 7-day retention after multiple-testing correction and shows no benefit on 1-day
  retention or engagement, so the product recommendation is **keep the gate at level 30
  (do not ship gate_40)** — explicitly conditional on auditing the flagged SRM because
  the allocation imbalance, though small, is statistically detectable. Show
  `reports/cookie_cats_report.md` and the Cookie Cats tab in the app.

## 3:50–4:30 — App, reproducibility, engineering

- Open the Streamlit app (`make app`): 7 tabs using library functions only; screenshot
  overview in `docs/img/app_overview.png`.
- Show `git log --oneline --graph` (feature branch per phase, Conventional Commits, merged
  after tests/lint), `make test`, `make lint`, `results/summary.json`, CI workflow.
- Mention independent cross-model audits (Claude + Codex reviewers) used to catch issues
  (e.g., O(n²) Hodges–Lehmann memory, one-sided power sign, tautological crossing check,
  report wording/provenance) — all verified and fixed.

## 4:30–5:00 — Limitations and honesty

- One of 108 power-grid cells missed its tolerance (0.0845 vs α = 0.10, −3.27 SE) due to
  Monte Carlo noise; the committed exact double-binomial probability for that cell is
  0.1003 in `results/summary.json`, confirming calibration; kept pre-registered. Tolerance floor at α = 0.01 is loose and disclosed.
- Two headline CV targets diverge (peeking FP ~21% vs 18%; OBF power cost ~2 pp vs 6 pp);
  documented in `docs/cv-alignment.md` with recommended CV rewording.
- Cookie Cats: flagged SRM, no pre-period covariate/denominator for CUPED/ratio, 14-day
  window only.
- Next steps parked in `docs/next-steps.md` (causal inference, assignment service,
  survival sequential, cloud deployment, additional case studies).
