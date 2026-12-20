# Next Steps (Parked Out of Scope)

Items intentionally parked to keep this project focused on the canonical Definition of Done
in `docs/context/00_PROJECT_INSTRUCTIONS.md`:

- **Causal inference beyond randomised A/B tests** — difference-in-differences,
  instrumental variables, synthetic control, heterogeneous treatment effect estimation
  (beyond CUPED/ratio delta-method).
- **Sequential methods** — Bayesian dynamic borrowing, group-sequential designs for
  survival/time-to-event endpoints, always-valid confidence sequences (e.g. mixture
  sequential probability ratio tests), futility boundaries and information-adaptive
  monitoring dashboards.
- **Experimentation platform pieces** — assignment service / SDK, feature flags, warehouse
  integrations, metric definition registry, automated SRM alerting and experiment health
  monitoring.
- **Deployment** — Streamlit Community Cloud or containerised deployment of the app
  (currently local `make app` + screenshots; no cloud hosting credentials are in scope).
- **Additional case studies** — e.g. synthetic ratio-metric demo with revenue/visitor
  denominators, multi-metric experiment families with FWER vs FDR trade-off demos, or
  other public datasets (only Cookie Cats is the primary case study here).
- **Statistical extensions** — regression adjustment / ANCOVA small-sample corrections for
  CUPED, quantile or winsorised treatment effects, survival metrics, graphical multiple
  testing procedures, zero-inflated or clustered ratio metrics.
- **Larger-scale validation** — more Monte Carlo reps/seed ensembles for tighter SEs,
  continuous-time peeking monitoring simulations, and binary-endpoint sequential
  calibration in the headline grid.
- **Publishing** — no git remote is configured in this environment; the repository is
  ready to push to a public GitHub repo (MIT license, CI workflow, README, reports,
  figures, screenshots included; raw Cookie Cats CSV excluded by `.gitignore`).

## Operational notes

- Run `make validate` for the full pre-registered Monte Carlo suite (≈3–4 minutes).
- Run `make report` to regenerate Cookie Cats results, figures, `results/summary.json`,
  `reports/REPORT.md`, `reports/cookie_cats_report.md` and `docs/cv-alignment.md`.
- Any change to statistical routines should be accompanied by an update to the relevant
  Monte Carlo validation checks and a re-run before updating CV-facing claims.
