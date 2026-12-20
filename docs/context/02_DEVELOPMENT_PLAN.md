# Development Plan — A/B Testing & Experimentation Toolkit

> Phased execution for `00_PROJECT_INSTRUCTIONS.md`. Each phase merges a branch and leaves a
> verifiable state. Typical timeline ~5–7 focused days.

---

## Phase map

| Phase | Theme | Branch | End state |
|---|---|---|---|
| 1 | Package scaffold + core stats | `feature/package-core` | installable `experimentkit`, stats helpers, power module + tests |
| 2 | Sequential + multiplicity + SRM | `feature/power-sequential` | alpha spending/OBF boundaries, tests, Holm/BH, SRM |
| 3 | CUPED, ratio delta, Bayesian | `feature/cuped-ratio-bayes` | estimators implemented + unit tests |
| 4 | Monte Carlo validation | `feature/validation` | full grid + peeking simulation results JSON + figures |
| 5 | Cookie Cats case study | `feature/cookie-cats-case` | pipeline, results JSON, charts, stakeholder report |
| 6 | Streamlit app | `feature/streamlit-app` | 7-tab app using library + screenshots |
| 7 | Report + polish | `feature/report` | REPORT.md, README, cv-alignment, CI green |

---

## Phase 1 — Package scaffold + power/stats
- `pyproject.toml` (hatchling/setuptools, src layout, deps numpy scipy statsmodels pandas streamlit
  matplotlib pytest ruff); `src/experimentkit/__init__.py`; Makefile; README stub; CI workflow
  (ruff + pytest).
- `stats.py`: two-proportion test, Welch t-test, bootstrap CI. `power.py`: binary/mean power,
  sample size, MDE functions per 01 §3.1.
- Tests: known textbook cases + compare Statsmodels; hand-computed example.
- **Acceptance:** `pip install -e .` works; `import experimentkit`; tests/lint green.

## Phase 2 — Sequential, multiplicity, SRM
- `sequential.py`: OBF/Pocock Lan–DeMets spending; boundaries K looks via MVN integration or root
  finding; analyze_interim; tests (spending at t=1 = α, boundary shapes, simulation calibration
  small).
- `multiplicity.py`: Holm, Bonferroni, BH match statsmodels; `srm.py` chi-square SRM check.
- **Acceptance:** unit tests green; boundaries calibrated in small simulation.

## Phase 3 — CUPED, ratio delta method, Bayesian
- `cuped.py` per 01 §3.3; tests theta≈Cov/Var, variance reduction ≈1−ρ².
- `ratio.py` per 01 §3.4; tests vs bootstrap/linearization.
- `bayesian.py` per 01 §3.5; tests closed-form P(B>A), calibration toy.
- **Acceptance:** all unit tests green; docstrings include formulas/references.

## Phase 4 — Monte Carlo validation
- `configs/mc.yaml` pre-registers grid/reps/seed/looks; `validation/monte_carlo.py` implements:
  power/Type I/CI coverage grid; CUPED, delta ratio, Bayesian validation; sequential peeking
  simulation (K=14 daily looks, always-peek FP, OBF FWER + power cost).
- Efficient vectorized simulation; full run target feasible runtime (minutes, not hours); save
  `results/mc_validation.json` with SEs and pass flags; figures for report/app
  (`figures/mc_power_calibration.png`, `figures/mc_peeking.png`).
- **Acceptance:** full `make validate` completes; numbers compared to CV targets in
  `docs/cv-alignment.md`; CI uses fast reduced-rep subset.

## Phase 5 — Cookie Cats case study
- `scripts/download_data.py` + `cases/cookie_cats/data.py`: download `cookie_cats.csv` (Kaggle
  `yufengg/cookie-cats` or mirror), verify 90,189 rows/columns/hash, manifest, gitignored raw.
- `analyze.py`: data quality, SRM, metric tests/CIs/effect sizes, Holm correction, robustness
  (outlier exclusion, power/MDE at n), recommendation logic; save `results/cookie_cats.json`.
- `report.py` + figures + `reports/cookie_cats_report.md` (stakeholder readout).
- **Acceptance:** numbers all computed from CSV; report includes SRM caveat, corrected p-values,
  ship recommendation; `make report` reproducible.

## Phase 6 — Streamlit app
- `app/streamlit_app.py`: 7 tabs per 01 §6 using library functions + saved results/charts; cached
  data; clean minimal layout; run `streamlit run app/streamlit_app.py`; screenshots `docs/img/`.
- **Acceptance:** app launches without errors, all tabs render, controls work; no duplicated
  statistics logic outside library.

## Phase 7 — Report + polish
- `scripts/build_report.py`: renders `reports/REPORT.md` from JSON (methodology summary, MC grid
  table, peeking results, case study headline, limitations); polished README (features, install,
  quickstart code snippets, results, app screenshots, how to run, repo tree).
- `docs/cv-alignment.md` target vs measured; final full run `make validate report test lint`; tag
  `v1.0`; rehearse 5-min demo (peeking inflation → OBF → CUPED/ratio/Bayes → Cookie Cats readout).

---

## Risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Sequential boundaries numerical integration fiddly | Medium | Use MVN correlation structure recursive integration (Armitage-McPherson-Rowe) or implement boundary via simulation calibration; test with known K/α; cite Lan–DeMets formulas |
| Peeking FP not exactly 18% / power cost not 6 pp | Medium-High | Pre-register config; report actual ± SE; tolerance acceptable (e.g., FP 15–21%, power cost 4–8 pp); flag CV alignment rather than fishing |
| Full MC grid slow | Medium | Vectorized numpy, moderate reps (2k–5k), precompute grids; CI reduced reps; report runtime; ensure total run reasonable |
| Cookie Cats download unreliable (Kaggle auth) | Medium | Try HF/GitHub mirrors; allow local CSV fallback with checksum verification; document source/checksum |
| SRM p≈0.009 complicates ship recommendation | Medium | Report SRM transparently, discuss absolute imbalance (~0.4pp) and caveat; base decision on corrected retention results + robustness |
| Bayesian functions slow with MC sampling | Low | Exact closed form for Beta-Binomial P(B>A) via sum/integration; fixed seed MC for CrI with enough draws; tests tolerance |
| App duplicates logic or breaks | Low | Import library only; smoke test via `streamlit run` manual; keep charts simple |
| Scope creep (more datasets/methods) | Medium | Park in next-steps; DoD checklist is judge |

## Final deliverables
- [ ] Public GitHub repo `ab-testing-toolkit`, MIT license (or Apache-2.0), installable package
- [ ] `results/{summary.json, mc_validation.json, cookie_cats.json}`, `reports/*.md`, figures,
      screenshots, `docs/cv-alignment.md`
- [ ] CI: ruff + pytest (fast) + validation smoke; 5-min demo notes `docs/DEMO.md`
- [ ] README quickstart with code examples for each library method
