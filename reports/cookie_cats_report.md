# Cookie Cats A/B Test — Stakeholder Readout

**Experiment:** moving the first progression gate from level 30 (`gate_30`, control) to level 40 (`gate_40`, treatment) in the mobile puzzle game *Cookie Cats* (Tactile Games).  
**Dataset:** 90,189 users (`gate_30` = 44,700, `gate_40` = 45,489); generated from `results/cookie_cats.json` (pipeline commit `8caa543c6e06`, 2026-12-20T20:14:59.786789+00:00, seed 42).

## Recommendation: DO NOT SHIP gate_40 — keep gate_30 (conditional on SRM audit)

Do not ship gate_40 based on this readout; keep the current gate at level 30 (gate_30). After Holm correction across the three-metric family, retention_7 -0.82 pp (Holm p=0.0047) shows statistically significant harm to retention. Other primary retention metric(s): retention_1 -0.59 pp (Holm p=0.1488). The negative retention point estimates support keeping the current gate. SRM caveat (recommendation is conditional on an assignment/logging audit): the allocation check flags a sample-ratio mismatch (chi-square=6.90, p=0.0086; observed gate_40 share 50.437% vs expected 50.0%, a 0.437 pp arm-share deviation). The imbalance is small but statistically detectable; audit assignment/logging pipelines before acting on this result, and re-run the experiment if the audit finds a problem.

### Executive summary

- **7-day retention** fell from 19.02% (`gate_30`) to 18.20% (`gate_40`): **-0.82 pp** (relative -4.31%), raw p = 0.0016, **Holm-adjusted p = 0.0047** — statistically significant after correction.
- **1-day retention** moved from 44.82% to 44.23%: -0.59 pp (relative -1.32%), raw p = 0.0744, Holm-adjusted p = 0.1488.
- **Engagement (`sum_gamerounds`)** mean was 52.46 vs 51.30 rounds (difference -1.16, relative -2.21%), Welch p = 0.3759, Holm p = 0.3759; Mann–Whitney p = 0.0502.
- **SRM check flagged:** χ² = 6.902, p = 0.00861 (arm-share deviation 0.437 pp). This is a caveat: audit assignment/logging before acting on a close call.

> **Plain-language summary:** Moving the gate from level 30 to 40 made players less likely to come back after a week while not improving short-term retention or rounds played. The evidence points to keeping the gate at level 30. Because the split of players between arms is slightly off 50/50 (a flagged SRM), the result should be confirmed after an assignment/logging audit or a re-run before any final product change.

## 1. Data quality and validation

- Loaded **90,189** rows and **5** columns (`userid`, `version`, `sum_gamerounds`, `retention_1`, `retention_7`) from `data/cookie_cats.csv`; SHA-256 verified against `configs/cookie_cats.yaml` (`5ab54d761fbddcd5…`).
- Missing values: 0; duplicate rows: 0; unique `userid`: 90,189; version levels: ['gate_30', 'gate_40'].
- Group counts: `gate_30` = 44,700, `gate_40` = 45,489.
- `sum_gamerounds` is heavily right-skewed: median 16, mean 51.87, SD 195.05, 99th pct 493, max 49,854 (top 10 values: [49854, 2961, 2640, 2438, 2294, 2251, 2156, 2124, 2063, 2015]). `sum_gamerounds > 10000` flags 1 user(s).

## 2. Sample Ratio Mismatch (SRM) check

We test observed arm counts against the intended 50/50 allocation with Pearson's chi-square goodness-of-fit test at α = 0.05.

| Arm | Observed users | Expected users | Observed share | Relative diff from expected |
|---|---:|---:|---:|---:|
| `gate_30` | 44,700 | 45,094.5 | 49.563% | -0.87% |
| `gate_40` | 45,489 | 45,094.5 | 50.437% | +0.87% |

- **χ² = 6.902**, df = 1, **p = 0.00861**, flag (`p < 0.05`): **YES**.
- Absolute count difference: 789 users (0.875 pp of total); maximum arm-share deviation from expected: 0.437 pp.
- **Interpretation:** an SRM flag is a data-quality warning, not proof of bias. The imbalance here is small in absolute terms, but because it is statistically detectable we report it prominently, keep the recommendation caveated, and recommend an assignment/logging audit before treating the result as decisive.

![Cookie Cats SRM check](../figures/cookie_cats_srm.png)

## 3. Primary metric results (treatment `gate_40` − control `gate_30`)

| Metric | Control | Treatment | Absolute diff | 95% CI | Relative lift | Raw p | Holm p | Reject (Holm) |
|---|---:|---:|---:|---|---:|---:|---:|:---:|
| `retention_1` | 44.82% | 44.23% | -0.59 pp | [-1.24, +0.06] pp | -1.32% | 0.0744 | 0.1488 | no |
| `retention_7` | 19.02% | 18.20% | -0.82 pp | [-1.33, -0.31] pp | -4.31% | 0.0016 | 0.0047 | yes |
| `sum_gamerounds` (mean) | 52.456 | 51.299 | -1.157 rounds | [-3.72, +1.40] rounds | -2.21% | 0.3759 | 0.3759 | no |

### Metric detail

- **retention_1:** Newcombe hybrid-Wilson 95% CI for difference [-1.24, +0.06] pp; Fisher exact p = 0.0747; relative-lift 95% CI [-2.74%, +0.13%].
- **retention_7:** Newcombe 95% CI [-1.33, -0.31] pp; Fisher exact p = 0.0016; relative-lift 95% CI [-6.89%, -1.66%].
- **sum_gamerounds:** Welch t = -0.885, df = 58595.5, 95% CI [-3.72, +1.40] rounds; bootstrap 95% CI [-3.96, +1.03] (2000 resamples, seed 42); Mann–Whitney p = 0.0502, Hodges–Lehmann shift = +0.000 rounds (CI +0.00 to +0.00; the Hodges–Lehmann median shift is 0 because `sum_gamerounds` is integer-valued with heavy ties, so the rank test is a distributional robustness check and does not estimate the mean difference).

![Cookie Cats retention CIs](../figures/cookie_cats_retention_ci.png)

![Cookie Cats sum_gamerounds distribution](../figures/cookie_cats_gamerounds_dist.png)

## 4. Multiple-testing correction

The primary family is the **3 metrics** (`retention_1`, `retention_7`, `sum_gamerounds`) at family-wise α = 0.05. **Holm** is the primary correction; Benjamini–Hochberg is reported as an FDR sensitivity.

| Metric | Raw p | Raw reject | Holm-adjusted p | Holm reject | BH-adjusted p | BH reject |
|---|---:|---:|---:|:---:|---:|:---:|
| `retention_1` | 0.07441 | no | 0.14882 | no | 0.11161 | no |
| `retention_7` | 0.00155 | yes | 0.00466 | yes | 0.00466 | yes |
| `sum_gamerounds` | 0.37592 | no | 0.37592 | no | 0.37592 | no |

Holm rejects the null for: `retention_7`

## 5. Sensitivity and robustness

### 5.1 Outlier exclusion (`sum_gamerounds`)

Rule: `sum_gamerounds > 10000` — 1 row(s) excluded (max by arm: {'gate_30': 49854, 'gate_40': 2640}). Excluded: userid 6390605 (`gate_30`, 49,854 rounds).

| Analysis | n control | n treatment | Mean control | Mean treatment | Diff | 95% CI | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| With outlier (primary) | 44,700 | 45,489 | 52.456 | 51.299 | -1.157 | [-3.72, +1.40] | 0.3759 | 0.3759 |
| Excluding outlier | 44,699 | 45,489 | 51.342 | 51.299 | -0.043 | [-1.38, +1.30] | 0.9495 | 0.9495 |

Conclusion direction unchanged: **yes**; raw significance unchanged: **yes**.

### 5.2 Non-parametric and SRM robustness

- Mann–Whitney U test for `sum_gamerounds`: p = 0.0502; Hodges–Lehmann shift = +0.000 rounds. Holm family using Mann–Whitney p for gamerounds rejects: `retention_7`.
- The SRM flag and its implications for interpretation are discussed in Section 2 and carried into the recommendation as an explicit condition for acting on the result.

## 6. Power and minimum detectable effect context

At the observed sample sizes (~44,700 vs 45,489 users per arm), α = 0.05, and 80% power:

| Metric | Baseline | Detectable MDE (abs) | Detectable MDE (rel) | Observed effect (rel) | Post-hoc power |
|---|---:|---:|---:|---:|---:|
| `retention_1` | 44.82% | 0.929 pp | 2.07% | -1.32% | 0.430 |
| `retention_7` | 19.02% | 0.738 pp | 3.88% | -4.31% | 0.886 |
| `sum_gamerounds` | 52.456 rounds | 3.64 rounds | 6.94% | -2.21% | 0.144 |

**Reading the power table:** the experiment had 80% power to detect relative retention changes of roughly 2.07% (1-day) and 3.88% (7-day). The observed 7-day effect (-4.31%) exceeds the 7-day MDE and is statistically significant after Holm correction; the observed 1-day effect (-1.32%) is below its MDE and is not significant after correction. Post-hoc power is descriptive only and is not used for the decision.

![Cookie Cats power and MDE](../figures/cookie_cats_power.png)

## 7. Limitations and assumptions

- sum_gamerounds is heavily right-skewed (median far below the mean, with a single extreme outlier in gate_30 documented in results/cookie_cats.json); mean-difference inference relies on Welch + bootstrap and is checked with Mann-Whitney and outlier exclusion.
- CUPED and ratio metrics are not applicable to this public dataset (no pre-experiment covariate or per-user denominator is released); analysis uses user-level outcomes only.
- The dataset covers 14 days post-install and a single gate placement; it does not include monetisation or long-term retention beyond day 7.
- Randomisation is assumed at the user level and independent across users; the allocation-check result is reported in Section 2 rather than silently assumed perfect.
- Multiple-testing correction covers the three pre-declared primary metrics; subgroup or post-hoc slices are not tested to avoid data dredging.

## 8. Methodology, reproducibility and source

- **Pipeline:** `cases/cookie_cats/analyze.py` using the `experimentkit` library (`stats.two_proportion_test`, `stats.two_sample_mean_test`, `stats.bootstrap_ci`, `power`, `multiplicity.holm`, `srm.srm_check`). Library version `1.0.0`.
- **Reproduce:** `make data && make report` (or `python scripts/run_cookie_cats.py`). Config: `configs/cookie_cats.yaml` (SHA-256 `fc2846394482d7e2…`); seed 42; results JSON: `results/cookie_cats.json`.
- **Source and license:** https://www.kaggle.com/datasets/yufengg/cookie-cats — Cookie Cats by Tactile Games, public educational/research dataset via Kaggle/DataCamp. Raw CSV is not committed; the download script verifies row count, columns, group counts and SHA-256. Public educational/research dataset released with DataCamp's A/B testing material and hosted on Kaggle (yufengg/cookie-cats). Cookie Cats is a mobile game by Tactile Games; dataset authorship belongs to Tactile Games / DataCamp. Raw CSV is not committed to this repository (see .gitignore); the download script fetches a copy and records its SHA-256 in data/manifest.json.
