# Project Instructions — A/B Testing & Experimentation Toolkit (CV P5)

> **Canonical file.** Paste into an AI coding agent context; keep a copy at `docs/context/` in the
> repo. Files `01`–`03` elaborate. If anything contradicts this file, this file wins.

---

## 1. Mission

Build an **installable Python experimentation library** covering power analysis, sequential testing
with alpha spending, CUPED variance reduction, delta-method inference for ratio metrics, Bayesian
readouts, multiple-testing correction and sample-ratio-mismatch checks; **validate every estimator
by Monte Carlo simulation** (Type I error, power, CI coverage, peeking false-positive inflation,
alpha-spending power cost); and **apply the toolkit to a 90,189-user mobile game experiment**
(Cookie Cats public dataset) to produce a stakeholder readout with SRM checks, multiple-testing
correction and an evidence-based ship recommendation, plus a **Streamlit** interactive app.

This substantiates CV P5 (*A/B Testing & Experimentation Toolkit*) and is portfolio evidence for
Data Scientist / Product Analyst / experimentation roles. Public dataset; not employer data.

## 2. Owner & situation

- Sarp Can Karaman, fourth-year Computer Engineering student, Haliç University.
- Strong Python/statistics; wants a clean, tested, installable statistical library + polished
  case study proving methodological rigor (not a one-off notebook).
- Environment: Arch Linux terminal-first, Python 3.12. Agent writes well-documented statistical
  code with formulas in docstrings, tests against known values/simulations, and honest reporting.

## 3. CV traceability — exact claims to substantiate

Canonical bullets (`PROFILE.md` §4, P5):

| # | Claim (EN canonical) | Required implementation evidence |
|---|---|---|
| a | Built an installable experimentation library covering power analysis, sequential testing with alpha spending, CUPED variance reduction, delta-method inference for ratio metrics, and Bayesian readouts. | `pyproject.toml` installable package (`pip install -e .`); modules/functions for each method with docs/tests; all five capabilities exposed in library and app. |
| b | Validated every estimator by Monte Carlo simulation, confirming nominal Type I error, requested-versus-achieved power agreement, and correct confidence-interval coverage across a parameter grid. | `validation/monte_carlo.py`: parameter grid over α, power, effect size, metric type; N reps; results table/JSON showing empirical Type I error vs nominal, achieved vs target power, CI coverage vs nominal within tolerance. |
| c | Quantified the false positive inflation from repeated significance testing (18% under daily peeking versus a nominal 5%) and demonstrated that O'Brien–Fleming alpha spending restores calibration at a measured 6% power cost. | Sequential simulation: fixed horizon with K daily looks; always-peek false positive targeted ~18% vs nominal 5%; O'Brien–Fleming alpha-spending boundaries restore FWER ≈ ≤5% with achieved power ~6 pp lower than fixed-horizon target (~80%→~74%); exact measured values saved. |
| d | Applied the toolkit to a 90k-user mobile game experiment, producing a stakeholder readout with sample ratio mismatch checks, multiple-testing correction, and an evidence-based ship recommendation. | Cookie Cats dataset (90,189 users) analysis pipeline: SRM chi-square check, three metrics with tests/CIs, Holm correction, sensitivity checks, charts, written stakeholder readout with clear ship/no-ship recommendation; Streamlit case-study tab. |

Turkish variants (same facts): *"kurulabilir bir deney kütüphanesi: güç analizi, alfa harcama ile
sıralı testler, CUPED varyans azaltma, oran metrikleri için delta yöntemi, Bayesçi değerlendirme"*,
*"Monte Carlo simülasyonu: Tip I hata, istenen/gerçekleşen güç, güven aralığı kapsaması"*,
*"günlük peek %18 vs nominal %5; O'Brien–Fleming alfa harcama kalibrasyonu %6 güç maliyeti"*,
*"90 bin kullanıcılı mobil oyun deneyi; örneklem oranı uyumsuzluğu, çoklu test düzeltmesi, yayına
alma önerisi"*.

### Acceptance targets vs. honesty rule

Targets: **18% daily-peeking FP vs 5% nominal; ~6% (6 pp) power cost for O'Brien–Fleming; 90,189-user
case study**. All numbers must be produced by committed code and saved to `results/summary.json`.
Monte Carlo values have sampling noise: report estimates, SEs/CI and simulation config (reps, seed,
grid, horizon, looks). If measured values differ materially from CV targets (e.g., 16% or 20% under
peeking, power cost 5–7 pp), record actuals and flag in `docs/cv-alignment.md`; choose a
scientifically defensible simulation design (pre-stated in `configs/mc.yaml`) rather than hunting
for parameters to match a headline. Similarly for Cookie Cats recommendation: base it on actual
corrected results and state SRM caveat honestly.

## 4. Scope

### In scope
- Installable library `experimentkit` (src layout, typed, docstrings with formulas, unit tests).
- Methods:
  - Power/sample-size analysis: two-arm tests for binary/proportion and continuous/mean metrics;
    MDE ↔ n; one/two-sided; allocation ratio.
  - Sequential testing / alpha spending: O'Brien–Fleming (Lan–DeMets spending function + group
    sequential boundaries), Pocock optional, always-valid/naive p-value peeking comparison; analysis
    schedule with K looks; boundary computation via numerical integration/MV normal or simulation.
  - CUPED: theta = Cov(Y,X)/Var(X), adjusted outcome Y_adj = Y − θ(X − EX_bar), variance reduction,
    treatment effect and CI on adjusted metric; test on synthetic correlated data.
  - Delta method inference for ratio metrics (e.g., clicks/sessions, revenue/visitor): point
    estimate, variance/covariance formula, CI, z-test.
  - Bayesian readouts: Beta-Binomial for conversion (posterior, P(B>A), expected loss, credible
    interval, expected lift); Normal-Normal/Student-t for continuous metrics (P(B>A), expected loss,
    ~95% CrI); optional decision recommendation helper.
  - Multiple-testing correction: Holm (primary), Bonferroni, Benjamini–Hochberg; adjusted p-values +
    reject flags.
  - SRM check: chi-square goodness-of-fit against expected allocation, p-value, observed/expected
    ratio, warning flag; optional sequential/monitoring note.
- Monte Carlo validation harness + report across parameter grid.
- Cookie Cats case study pipeline + stakeholder markdown report + charts.
- Streamlit app with tabs: Power & sample size; Sequential/peeking demo; CUPED; Ratio delta method;
  Bayesian; Multiplicity & SRM; Cookie Cats case study.
- pytest, ruff, CI, Makefile, README, REPORT, `results/summary.json`, `docs/cv-alignment.md`.

### Out of scope (park in `docs/next-steps.md`)
- Causal inference beyond randomised A/B (CUPED/delta only).
- Sequential Bayesian dynamic borrowing, group sequential for survival/time-to-event.
- Experiment assignment service/platform SDK, warehouse integrations.
- Deployment of Streamlit to cloud (local run + screenshots sufficient); optional Streamlit Community
  Cloud note in next steps.
- Other datasets/case studies (only Cookie Cats as primary; optional small synthetic demo in app).

## 5. Fixed tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.12, package `experimentkit` via `pyproject.toml` (`src/experimentkit/`) |
| Statistics | **NumPy, SciPy, Statsmodels** (power/ttest/proportions/norm, integration), pandas |
| App | **Streamlit** (`app/streamlit_app.py` or `app.py`) + matplotlib plotly? (Streamlit-native charts/matplotlib) |
| Case data | pandas + `requests`/`huggingface_hub` or local CSV download script; checksum |
| Tests / lint | pytest, ruff, optionally mypy |
| Automation | Makefile (`make install test lint validate report app`), `uv`/venv |

## 6. Working conventions

- **Git:** `feature/package-core`, `feature/power-sequential`, `feature/cuped-ratio-bayes`,
  `feature/multiplicity-srm`, `feature/validation`, `feature/cookie-cats-case`, `feature/streamlit-app`,
  `feature/report`. Conventional Commits, small PRs.
- **Code quality:** every statistical function has formula + assumptions + references in docstring;
  accepts arrays/summary stats; returns typed dataclasses/dicts; deterministic seeds where randomness
  used; no hidden global state; unit tests with hand-computed known values (e.g., textbook power,
  CUPED theta, delta method var) and Monte Carlo sanity tests (fast, small reps in CI; full reps in
  `make validate`).
- **Reproducibility:** configs under `configs/` (mc.yaml, cookie_cats.yaml); results JSON + run
  manifest (git SHA, seed, timestamp); `make validate` writes results; report generated from JSON.
- **Honesty:** no invented values; all report numbers pulled from results JSON; Monte Carlo results
  include SEs/config; Cookie Cats report uses actual loaded data, not hard-coded numbers.

## 7. Definition of Done

- [ ] `pip install -e .` (or `pip install .`) works; package importable as `experimentkit`; version
      and public API documented in README; `python -c "import experimentkit"` succeeds in clean env.
- [ ] Power module: sample-size/power for proportions & means; tests against Statsmodels/power
      formulas; returns n per arm, achieved power, MDE; handles alpha, power, ratio.
- [ ] Sequential module: alpha-spending function (O'Brien–Fleming) + group-sequential boundaries
      for K looks; analysis function returning reject/continue + nominal p + adjusted boundary;
      tests on known boundaries / calibration.
- [ ] CUPED: theta estimation, adjusted outcome, variance reduction %, effect/CI function; tests
      verify theta≈Cov/Var on synthetic and variance reduction ≈1−ρ².
- [ ] Ratio delta method: estimate, variance via delta method (using covariance), CI, z/p; tests
      match simulation/bootstrap reference within tolerance on synthetic ratio data.
- [ ] Bayesian readouts: Beta-Binomial & Normal-Normal functions with posterior summaries,
      P(treat > control), expected loss; tests validate calibration on simulation and closed forms.
- [ ] Multiple-testing (Holm primary, BH/Bonferroni) + SRM chi-square check; unit tests with known
      p-value sets (e.g., statsmodels multipletests match).
- [ ] Monte Carlo validation (`make validate` full run): parameter grid results in
      `results/mc_validation.json` + report table; Type I error ≈ nominal, achieved power ≈ target,
      CI coverage ≈ nominal across grid (within documented MC tolerance/SE). Includes sequential
      peeking simulation (K daily looks, fixed horizon, always-peek FP target ~18% vs nominal 5%)
      and O'Brien–Fleming calibration (FWER ≤ ~5%) + measured power cost (~6 pp target); Bayesian
      calibration checks (P(B>A), CrI coverage).
- [ ] Cookie Cats case study (`make report`): data loaded/validated (90,189 rows; group counts
      verified), SRM check computed & reported, retention_1/retention_7/sum_gamerounds analyses with
      effect sizes/CIs/raw p-values, Holm correction across metrics, sensitivity/robustness
      (skewed sum_gamerounds, power/MDE), charts, stakeholder readout `reports/cookie_cats_report.md`
      with explicit ship recommendation and SRM caveat; all numbers from pipeline.
- [ ] Streamlit app runs (`make app`) with all tabs functional; screenshots in `docs/img/`; app
      uses library functions (no duplicated logic).
- [ ] `make test`, `make lint`, CI green; `results/summary.json`, `reports/REPORT.md`, polished
      `README.md`, `docs/cv-alignment.md` complete.
- [ ] Explain without notes: peeking inflation mechanism, alpha-spending boundary, CUPED math, delta
      method formula for ratio, Bayesian expected loss vs p-value, why SRM matters, what Cookie Cats
      result implies.

## 8. How the AI assistant should behave

- Plan first; write formulas in docstrings and test against known values. Prefer closed-form/
  scipy/statsmodels where standard, but the library API must expose the method clearly.
- Never hard-code report numbers. Run pipeline, read JSON, render report.
- Simulation tuning: pre-register simulation design in `configs/mc.yaml` (horizon, looks, n
  calibration, reps, seed); report actuals with SE; do not silently tweak to match CV targets — flag
  divergences in `docs/cv-alignment.md`.
- Scope guard (§4); keep Streamlit simple and functional, not a frontend project.
