"""Monte Carlo validation harness for experimentkit estimators.

Implements the pre-registered validation design in ``configs/mc.yaml``:

1. **Fixed-horizon power grid** — for binary (two-proportion pooled z-test) and
   continuous (Welch t-test) endpoints across alpha ∈ {0.01, 0.05, 0.10},
   target power ∈ {0.5, 0.8, 0.9}, baseline rates / Cohen's d and relative
   effects, sample sizes are planned with ``experimentkit.power``.  Trials are
   simulated under H0 (Type I error) and H1 (empirical power and CI coverage).
   Continuous trials are simulated at the sufficient-statistic level (sample
   mean difference and chi-square sample variances), which is exact for normal
   data and avoids materialising millions of observations per trial.
2. **CUPED** — correlated pre/post data across ρ ∈ {0.3, 0.6, 0.8}; theta,
   variance reduction (≈ ρ²; residual variance ratio ≈ 1 − ρ²), Type I error,
   power vs unadjusted, CI coverage.
3. **Delta-method ratio** — skewed count numerator/denominator DGP; Type I
   error, empirical power, CI coverage, delta SE vs paired bootstrap SE.
4. **Bayesian readouts** — Beta–Binomial and Normal–Normal null/alternative
   calibration (P(B>A), CrI coverage, decision rate, expected loss, data-size
   effect).
5. **Sequential peeking (headline)** — K daily looks, Brownian z-paths under
   H0 and H1; always-peek false-positive rate vs O'Brien–Fleming alpha-spending
   FWER and power cost.

Every number is produced from seeded simulation; results are written to
``results/mc_validation.json`` together with run metadata, seeds and Monte
Carlo standard errors.  A reduced-rep ``fast`` mode is available for CI smoke
tests via ``scripts/run_validation.py --fast``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats

from experimentkit import bayesian, cuped, power, ratio, sequential

__all__ = [
    "exact_type1_two_proportions",
    "load_config",
    "fast_config",
    "run_power_grid",
    "run_cuped_validation",
    "run_ratio_validation",
    "run_bayesian_validation",
    "run_sequential_peeking",
    "run_validation",
    "save_figures",
]


def _mc_se(p: float, n: int) -> float:
    if n <= 0:
        return 0.0
    return float(np.sqrt(max(p * (1.0 - p), 0.0) / n))


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML config from ``path``."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fast_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a reduced-rep copy of the full config for CI smoke runs.

    Repetition counts are scaled down (never up); the parameter grid is kept
    intact so the schema and code paths match the full run.
    """
    fast = copy.deepcopy(cfg)
    fast["power_grid"]["reps"] = min(cfg["power_grid"]["reps"], 250)
    fast["cuped"]["reps"] = min(cfg["cuped"]["reps"], 60)
    fast["ratio"]["reps"] = min(cfg["ratio"]["reps"], 80)
    fast["ratio"]["bootstrap"]["reps_datasets"] = min(
        cfg["ratio"]["bootstrap"]["reps_datasets"], 15
    )
    fast["ratio"]["bootstrap"]["resamples"] = min(cfg["ratio"]["bootstrap"]["resamples"], 120)
    fast["bayesian"]["reps"] = min(cfg["bayesian"]["reps"], 40)
    fast["bayesian"]["n_draws"] = min(cfg["bayesian"]["n_draws"], 1500)
    fast["bayesian"]["length_comparison"]["n_small"] = 60
    fast["bayesian"]["length_comparison"]["n_large"] = 600
    fast["sequential_peeking"]["reps"] = min(cfg["sequential_peeking"]["reps"], 1000)
    return fast


# ---------------------------------------------------------------------------
# 1. Power / Type I / CI coverage grid
# ---------------------------------------------------------------------------

def _two_prop_z_reject(
    x_t: np.ndarray, n_t: int, x_c: np.ndarray, n_c: int, z_crit: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (reject, diff, ci_halfwidth) for two-proportion pooled z-test.

    CI half-width uses the unpooled Wald standard error, matching
    :func:`experimentkit.stats.two_proportion_test`.
    """
    p_t = x_t / n_t
    p_c = x_c / n_c
    diff = p_t - p_c
    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pool = np.sqrt(np.maximum(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c), 1e-18))
    z = diff / se_pool
    reject = np.abs(z) >= z_crit
    se_unpooled = np.sqrt(np.maximum(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c, 0.0))
    return reject, diff, z_crit * se_unpooled


def _simulate_binary_cell(
    p1: float,
    p2: float,
    n_c: int,
    n_t: int,
    alpha: float,
    reps: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    # Under H0: both arms have baseline rate p1.
    x_t0 = rng.binomial(n_t, p1, size=reps)
    x_c0 = rng.binomial(n_c, p1, size=reps)
    rej0, _d0, _hw0 = _two_prop_z_reject(x_t0, n_t, x_c0, n_c, z_crit)
    # Under H1: treatment rate p2, control rate p1.
    x_t1 = rng.binomial(n_t, p2, size=reps)
    x_c1 = rng.binomial(n_c, p1, size=reps)
    rej1, diff1, hw1 = _two_prop_z_reject(x_t1, n_t, x_c1, n_c, z_crit)
    true_diff = p2 - p1
    cover = np.abs(diff1 - true_diff) <= hw1
    return {
        "type1_error": float(rej0.mean()),
        "type1_se": _mc_se(float(rej0.mean()), reps),
        "achieved_power": float(rej1.mean()),
        "power_se": _mc_se(float(rej1.mean()), reps),
        "ci_coverage": float(cover.mean()),
        "coverage_se": _mc_se(float(cover.mean()), reps),
    }


def _simulate_mean_cell(
    delta: float,
    n_c: int,
    n_t: int,
    alpha: float,
    reps: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Exact sufficient-statistic simulation for normal endpoints (σ = 1).

    Sample mean differences are independent of sample variances; under normal
    data ``diff ~ N(true_delta, 1/n_t + 1/n_c)`` and
    ``(n−1)s² ~ χ²_{n−1}``.  The test statistic and CI use Welch's t with
    Satterthwaite df, matching ``experimentkit.stats.two_sample_mean_test``.
    """
    sd_diff = float(np.sqrt(1.0 / n_t + 1.0 / n_c))
    df_t = float(n_t + n_c - 2)
    def run(true_delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        diff = rng.normal(true_delta, sd_diff, size=reps)
        v_t = rng.chisquare(max(n_t - 1, 1), size=reps) / max(n_t - 1, 1)
        v_c = rng.chisquare(max(n_c - 1, 1), size=reps) / max(n_c - 1, 1)
        a, b = v_t / n_t, v_c / n_c
        se = np.sqrt(np.maximum(a + b, 1e-18))
        with np.errstate(divide="ignore", invalid="ignore"):
            df = (a + b) ** 2 / np.maximum(a**2 / max(n_t - 1, 1) + b**2 / max(n_c - 1, 1), 1e-300)
        df = np.where(np.isfinite(df), df, df_t)
        t_stat = diff / se
        p_val = 2 * stats.t.sf(np.abs(t_stat), df)
        reject = p_val < alpha
        t_crit = stats.t.ppf(1 - alpha / 2, df)
        hw = t_crit * se
        return reject, diff, hw

    rej0, _d0, _hw0 = run(0.0)
    rej1, diff1, hw1 = run(delta)
    cover = np.abs(diff1 - delta) <= hw1
    return {
        "type1_error": float(rej0.mean()),
        "type1_se": _mc_se(float(rej0.mean()), reps),
        "achieved_power": float(rej1.mean()),
        "power_se": _mc_se(float(rej1.mean()), reps),
        "ci_coverage": float(cover.mean()),
        "coverage_se": _mc_se(float(cover.mean()), reps),
    }



def exact_type1_two_proportions(
    n_c: int,
    n_t: int,
    p: float,
    alpha: float,
    chunk_rows: int = 256,
) -> float:
    """Exact H0 rejection probability of the pooled two-proportion z-test.

    Sums over the two independent binomial distributions
    ``X_c ~ Bin(n_c, p)``, ``X_t ~ Bin(n_t, p)`` using the same pooled z-test
    rejection rule as :func:`_two_prop_z_reject` (no continuity correction).
    Computed in row chunks so memory stays O(chunk_rows * n_c).  Used to
    cross-check a Monte Carlo grid cell analytically without relying on
    any uncommitted external verification.
    """
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    x_c = np.arange(n_c + 1)
    pc = x_c / n_c
    pmf_c = stats.binom.pmf(x_c, n_c, p)
    total = 0.0
    for start in range(0, n_t + 1, max(1, int(chunk_rows))):
        x_t = np.arange(start, min(start + max(1, int(chunk_rows)), n_t + 1))
        pt = (x_t / n_t)[:, None]
        pcc = pc[None, :]
        p_pool = ((x_t[:, None] + x_c[None, :]) / (n_t + n_c))
        se = np.sqrt(
            np.maximum(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c), 1e-18)
        )
        reject = np.abs((pt - pcc) / se) >= z_crit
        pmf_t = stats.binom.pmf(x_t, n_t, p)
        total += float(np.sum((pmf_t[:, None] * pmf_c[None, :]) * reject))
    return float(total)

def run_power_grid(cfg: dict[str, Any], seed: int | None = None) -> list[dict[str, Any]]:
    """Run the full factorial fixed-horizon power/calibration grid."""
    pcfg = cfg["power_grid"]
    seed = int(cfg["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed)
    reps = int(pcfg["reps"])
    crit = pcfg["criteria"]
    alphas = pcfg["alphas"]
    targets = pcfg["target_powers"]
    rows: list[dict[str, Any]] = []

    # Binary cells.
    for alpha in alphas:
        for target in targets:
            for baseline in pcfg["binary"]["baselines"]:
                for rel in pcfg["binary"]["relative_effects"]:
                    p2 = float(baseline * (1.0 + rel))
                    plan = power.power_two_proportions(
                        p1=baseline, p2=p2, alpha=alpha, power=target
                    )
                    sim = _simulate_binary_cell(
                        p1=baseline,
                        p2=p2,
                        n_c=plan.n_control,
                        n_t=plan.n_treatment,
                        alpha=alpha,
                        reps=reps,
                        rng=rng,
                    )
                    tol_type1 = max(
                        float(crit["type1_tolerance"]),
                        3 * _mc_se(float(alpha), reps),
                    )
                    tol_power = max(float(crit["power_tolerance"]), 3 * sim["power_se"])
                    tol_cov = max(
                        float(crit["coverage_tolerance"]), 3 * sim["coverage_se"]
                    )
                    pass_type1 = abs(sim["type1_error"] - alpha) <= tol_type1
                    pass_power = abs(sim["achieved_power"] - target) <= tol_power
                    pass_cov = abs(sim["ci_coverage"] - (1 - alpha)) <= tol_cov
                    rows.append(
                        {
                            "metric": "binary",
                            "baseline": float(baseline),
                            "effect_parameter": float(rel),
                            "effect_label": "relative_lift",
                            "true_effect": p2 - baseline,
                            "alternative_rate": p2,
                            "alpha": float(alpha),
                            "target_power": float(target),
                            "n_per_arm": int(plan.n_control),
                            "n_treatment": int(plan.n_treatment),
                            "n_total": int(plan.n_total),
                            "analytical_achieved_power": float(plan.achieved_power),
                            **sim,
                            "reps": reps,
                            "tolerance_type1": tol_type1,
                            "tolerance_power": tol_power,
                            "tolerance_coverage": tol_cov,
                            "pass_type1": bool(pass_type1),
                            "pass_power": bool(pass_power),
                            "pass_coverage": bool(pass_cov),
                            "pass": bool(pass_type1 and pass_power and pass_cov),
                        }
                    )

    # Continuous cells (sigma = 1, baseline mean 0).
    for alpha in alphas:
        for target in targets:
            for d in pcfg["continuous"]["cohens_d"]:
                plan = power.power_two_means(
                    delta=float(d), sigma=1.0, alpha=alpha, power=target
                )
                sim = _simulate_mean_cell(
                    delta=float(d),
                    n_c=plan.n_control,
                    n_t=plan.n_treatment,
                    alpha=alpha,
                    reps=reps,
                    rng=rng,
                )
                tol_type1 = max(float(crit["type1_tolerance"]), 3 * _mc_se(float(alpha), reps))
                tol_power = max(float(crit["power_tolerance"]), 3 * sim["power_se"])
                tol_cov = max(float(crit["coverage_tolerance"]), 3 * sim["coverage_se"])
                pass_type1 = abs(sim["type1_error"] - alpha) <= tol_type1
                pass_power = abs(sim["achieved_power"] - target) <= tol_power
                pass_cov = abs(sim["ci_coverage"] - (1 - alpha)) <= tol_cov
                rows.append(
                    {
                        "metric": "continuous",
                        "baseline": 0.0,
                        "effect_parameter": float(d),
                        "effect_label": "cohens_d",
                        "true_effect": float(d),
                        "alternative_rate": None,
                        "alpha": float(alpha),
                        "target_power": float(target),
                        "n_per_arm": int(plan.n_control),
                        "n_treatment": int(plan.n_treatment),
                        "n_total": int(plan.n_total),
                        "analytical_achieved_power": float(plan.achieved_power),
                        **sim,
                        "reps": reps,
                        "tolerance_type1": tol_type1,
                        "tolerance_power": tol_power,
                        "tolerance_coverage": tol_cov,
                        "pass_type1": bool(pass_type1),
                        "pass_power": bool(pass_power),
                        "pass_coverage": bool(pass_cov),
                        "pass": bool(pass_type1 and pass_power and pass_cov),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# 2. CUPED validation
# ---------------------------------------------------------------------------

def run_cuped_validation(cfg: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    ccfg = cfg["cuped"]
    seed = int(cfg["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed + 101)
    reps = int(ccfg["reps"])
    n_arm = int(ccfg["n_per_arm"])
    tau = float(ccfg["true_tau"])
    alpha = float(ccfg["alpha"])
    results: list[dict[str, Any]] = []

    for rho in ccfg["rhos"]:
        rho = float(rho)
        vr_alt: list[float] = []
        theta_alt: list[float] = []
        raw_effects: list[float] = []
        adj_effects: list[float] = []
        raw_reject_h0 = 0
        adj_reject_h0 = 0
        raw_reject_h1 = 0
        adj_reject_h1 = 0
        adj_cover_h1 = 0
        raw_cover_h1 = 0
        for shade in ("null", "alt"):
            for _ in range(reps):
                t_bool = np.zeros(2 * n_arm, dtype=bool)
                t_bool[n_arm:] = True
                x = rng.normal(0.0, 1.0, size=2 * n_arm)
                eps = rng.normal(0.0, 1.0, size=2 * n_arm)
                y = (
                    (tau if shade == "alt" else 0.0) * t_bool
                    + rho * x
                    + np.sqrt(1 - rho**2) * eps
                )
                res = cuped.cuped_test(t_bool, y, x, alpha=alpha)
                if shade == "null":
                    raw_reject_h0 += int(res.raw_p_value < alpha)
                    adj_reject_h0 += int(res.adjusted_p_value < alpha)
                else:
                    raw_reject_h1 += int(res.raw_p_value < alpha)
                    adj_reject_h1 += int(res.adjusted_p_value < alpha)
                    true_tau = tau
                    raw_cover_h1 += int(res.raw_ci_lower <= true_tau <= res.raw_ci_upper)
                    adj_cover_h1 += int(res.adjusted_ci_lower <= true_tau <= res.adjusted_ci_upper)
                    vr_alt.append(res.variance_reduction_pct / 100.0)
                    theta_alt.append(res.theta)
                    raw_effects.append(res.raw_effect)
                    adj_effects.append(res.adjusted_effect)

        type1_raw = raw_reject_h0 / reps
        type1_adj = adj_reject_h0 / reps
        power_raw = raw_reject_h1 / reps
        power_adj = adj_reject_h1 / reps
        cov_raw = raw_cover_h1 / reps
        cov_adj = adj_cover_h1 / reps
        obs_vr = float(np.mean(vr_alt))
        results.append(
            {
                "rho": rho,
                "n_per_arm": n_arm,
                "reps_per_scenario": reps,
                "true_tau": tau,
                "alpha": alpha,
                "theta_mean": float(np.mean(theta_alt)),
                "theta_sd": float(np.std(theta_alt, ddof=1)),
                "variance_reduction_observed": obs_vr,
                "variance_reduction_se": float(np.std(vr_alt, ddof=1) / np.sqrt(len(vr_alt))),
                "residual_variance_ratio_observed": float(1.0 - obs_vr),
                "theoretical_variance_reduction_rho2": float(rho**2),
                "theoretical_residual_variance_ratio": float(1.0 - rho**2),
                "type1_error_raw": float(type1_raw),
                "type1_error_cuped": float(type1_adj),
                "type1_se": _mc_se(type1_adj, reps),
                "power_raw": float(power_raw),
                "power_cuped": float(power_adj),
                "power_gain_pp": float(100 * (power_adj - power_raw)),
                "power_se_raw": _mc_se(power_raw, reps),
                "power_se_cuped": _mc_se(power_adj, reps),
                "ci_coverage_raw": float(cov_raw),
                "ci_coverage_cuped": float(cov_adj),
                "coverage_se_cuped": _mc_se(cov_adj, reps),
                "raw_effect_mean": float(np.mean(raw_effects)),
                "adjusted_effect_mean": float(np.mean(adj_effects)),
                "pass_type1": bool(abs(type1_adj - alpha) <= max(0.02, 3 * _mc_se(alpha, reps))),
                "pass_variance_reduction": bool(abs(obs_vr - rho**2) <= 0.03),
                "pass_coverage": bool(abs(cov_adj - (1 - alpha)) <= max(0.025, 3 * _mc_se(0.95, reps))),
            }
        )
    return {
        "config": {
            "reps_per_scenario": reps,
            "n_per_arm": n_arm,
            "true_tau": tau,
            "alpha": alpha,
            "rhos": [float(r) for r in ccfg["rhos"]],
        },
        "by_rho": results,
        "pass": bool(all(r["pass_type1"] and r["pass_variance_reduction"] and r["pass_coverage"] for r in results)),
    }


# ---------------------------------------------------------------------------
# 3. Delta-method ratio validation
# ---------------------------------------------------------------------------

def _ratio_dataset(
    rng: np.random.Generator,
    n: int,
    baseline_ratio: float,
    lift: float,
    lam_x: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = 1.0 + rng.poisson(lam_x, size=n).astype(float)
    y = rng.poisson(baseline_ratio * (1.0 + lift) * x).astype(float)
    return y, x


def run_ratio_validation(cfg: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    rcfg = cfg["ratio"]
    seed = int(cfg["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed + 202)
    reps = int(rcfg["reps"])
    n_arm = int(rcfg["n_per_arm"])
    alpha = float(rcfg["alpha"])
    b_ratio = float(rcfg["baseline_ratio"])
    lift = float(rcfg["lift"])
    lam_x = float(rcfg["lambda_x"])

    # Null scenario (equal arm ratios): Type I error and CI coverage of 0.
    null_reject = 0
    null_cover = 0
    null_se_t: list[float] = []
    null_se_c: list[float] = []
    for _ in range(reps):
        y_t, x_t = _ratio_dataset(rng, n_arm, b_ratio, 0.0, lam_x)
        y_c, x_c = _ratio_dataset(rng, n_arm, b_ratio, 0.0, lam_x)
        ab = ratio.ratio_ab_test(y_t, x_t, y_c, x_c, alpha=alpha)
        null_reject += int(ab.p_value < alpha)
        null_cover += int(ab.ci_lower <= 0.0 <= ab.ci_upper)
        null_se_t.append(ab.se_treatment)
        null_se_c.append(ab.se_control)

    # Alternative scenario: treatment ratio lifted by `lift`.
    alt_reject = 0
    alt_cover_abs = 0
    alt_cover_rel = 0
    alt_diffs: list[float] = []
    alt_lifts: list[float] = []
    true_diff = b_ratio * lift
    for _ in range(reps):
        y_t, x_t = _ratio_dataset(rng, n_arm, b_ratio, lift, lam_x)
        y_c, x_c = _ratio_dataset(rng, n_arm, b_ratio, 0.0, lam_x)
        ab = ratio.ratio_ab_test(y_t, x_t, y_c, x_c, alpha=alpha)
        alt_reject += int(ab.p_value < alpha)
        alt_cover_abs += int(ab.ci_lower <= true_diff <= ab.ci_upper)
        alt_cover_rel += int(
            ab.relative_lift_ci_lower <= lift <= ab.relative_lift_ci_upper
        )
        alt_diffs.append(ab.diff)
        alt_lifts.append(ab.relative_lift)

    # Bootstrap reference for SE and CI coverage on a subsample of null datasets.
    bcfg = rcfg["bootstrap"]
    n_boot_ds = int(bcfg["reps_datasets"])
    n_boot = int(bcfg["resamples"])
    brng = np.random.default_rng(int(bcfg["seed"]))
    boot_cov = 0
    se_ratios: list[float] = []
    for _ in range(n_boot_ds):
        y_t, x_t = _ratio_dataset(brng, n_arm, b_ratio, 0.0, lam_x)
        y_c, x_c = _ratio_dataset(brng, n_arm, b_ratio, 0.0, lam_x)
        ab = ratio.ratio_ab_test(y_t, x_t, y_c, x_c, alpha=alpha)
        # Paired unit bootstraps (vectorised buckets for memory safety).
        boots = np.empty(n_boot, dtype=float)
        chunk = max(1, int(2_000_000 // n_arm))
        done = 0
        while done < n_boot:
            m = min(chunk, n_boot - done)
            idx_t = brng.integers(0, n_arm, size=(m, n_arm))
            idx_c = brng.integers(0, n_arm, size=(m, n_arm))
            r_t = y_t[idx_t].sum(axis=1) / x_t[idx_t].sum(axis=1)
            r_c = y_c[idx_c].sum(axis=1) / x_c[idx_c].sum(axis=1)
            boots[done : done + m] = r_t - r_c
            done += m
        lo_q, hi_q = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
        boot_cov += int(lo_q <= 0.0 <= hi_q)
        se_ratios.append(float(np.std(boots, ddof=1) / ab.se))

    type1 = null_reject / reps
    power = alt_reject / reps
    cov_null = null_cover / reps
    cov_alt = alt_cover_abs / reps
    cov_rel = alt_cover_rel / reps
    return {
        "config": {
            "reps": reps,
            "n_per_arm": n_arm,
            "alpha": alpha,
            "baseline_ratio": b_ratio,
            "lift": lift,
            "lambda_x": lam_x,
            "bootstrap_reps_datasets": n_boot_ds,
            "bootstrap_resamples": n_boot,
        },
        "null_type1_error": float(type1),
        "null_type1_se": _mc_se(type1, reps),
        "null_ci_coverage": float(cov_null),
        "null_ci_coverage_se": _mc_se(cov_null, reps),
        "alt_power": float(power),
        "alt_power_se": _mc_se(power, reps),
        "alt_true_diff": float(true_diff),
        "alt_mean_diff": float(np.mean(alt_diffs)),
        "alt_diff_bias": float(np.mean(alt_diffs) - true_diff),
        "alt_abs_ci_coverage": float(cov_alt),
        "alt_abs_ci_coverage_se": _mc_se(cov_alt, reps),
        "alt_relative_ci_coverage": float(cov_rel),
        "alt_relative_ci_coverage_se": _mc_se(cov_rel, reps),
        "alt_mean_relative_lift": float(np.mean(alt_lifts)),
        "mean_delta_se_control": float(np.mean(null_se_c)),
        "mean_delta_se_treatment": float(np.mean(null_se_t)),
        "bootstrap_se_ratio_over_delta_mean": float(np.mean(se_ratios)),
        "bootstrap_se_ratio_over_delta_sd": float(np.std(se_ratios, ddof=1)),
        "bootstrap_ci_coverage_null": float(boot_cov / n_boot_ds),
        "pass_type1": bool(abs(type1 - alpha) <= max(0.02, 3 * _mc_se(alpha, reps))),
        "pass_coverage": bool(abs(cov_alt - (1 - alpha)) <= max(0.025, 3 * _mc_se(0.95, reps))),
        "pass_bootstrap_se": bool(abs(np.mean(se_ratios) - 1.0) <= 0.15),
    }


# ---------------------------------------------------------------------------
# 4. Bayesian calibration
# ---------------------------------------------------------------------------

def run_bayesian_validation(cfg: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    bcfg = cfg["bayesian"]
    seed = int(cfg["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed + 303)
    reps = int(bcfg["reps"])
    alpha = float(bcfg["alpha"])
    n_draws = int(bcfg["n_draws"])
    prob_threshold = 1 - alpha

    def summarize(records: list[dict[str, Any]], reps_: int, true_effect: float) -> dict[str, Any]:
        prob = np.array([r["prob"] for r in records])
        el_treat = np.array([r["el_treat"] for r in records])
        el_control = np.array([r["el_control"] for r in records])
        cover = np.array([r["cover"] for r in records])
        p_reject = float(np.mean(prob >= prob_threshold))
        ship = float(np.mean((prob >= prob_threshold) & (el_treat < el_control)))
        return {
            "reps": int(reps_),
            "true_effect": float(true_effect),
            "prob_better_mean": float(prob.mean()),
            "prob_better_se": float(prob.std(ddof=1) / np.sqrt(reps_)),
            "prob_better_median": float(np.median(prob)),
            "prob_ge_threshold_rate": p_reject,
            "prob_ge_threshold_se": _mc_se(p_reject, reps_),
            "ship_rate": ship,
            "cri_coverage": float(cover.mean()),
            "cri_coverage_se": _mc_se(float(cover.mean()), reps_),
            "expected_loss_treatment_mean": float(el_treat.mean()),
            "expected_loss_control_mean": float(el_control.mean()),
            "expected_loss_treatment_se": float(el_treat.std(ddof=1) / np.sqrt(reps_)),
        }

    # --- Beta-Binomial ---
    b_bin = bcfg["binary"]
    p_c = float(b_bin["p_control"])
    n_bin = int(b_bin["n_per_arm"])
    lift_bin = float(b_bin["relative_lift"])
    p_t_alt = p_c * (1.0 + lift_bin)
    bin_results: dict[str, Any] = {}
    for shade, pt in (("null", p_c), ("alternative", p_t_alt)):
        recs = []
        for i in range(reps):
            sc, st = rng.binomial(n_bin, p_c), rng.binomial(n_bin, pt)
            res = bayesian.bayes_binary(
                int(st), n_bin, int(sc), n_bin, alpha=alpha, n_draws=n_draws, seed=seed + i
            )
            true_diff = (pt - p_c) if shade == "alternative" else 0.0
            recs.append(
                {
                    "prob": res.probability_treat_better,
                    "el_treat": res.expected_loss_treatment,
                    "el_control": res.expected_loss_control,
                    "cover": res.diff_ci_lower <= true_diff <= res.diff_ci_upper,
                }
            )
        bin_results[shade] = summarize(recs, reps, p_t_alt - p_c if shade == "alternative" else 0.0)

    # Data-size effect: expected loss shrinks with more data (same lift).
    lc = bcfg["length_comparison"]
    length_binary: dict[str, Any] = {}
    for label, n_arm in (("small", int(lc["n_small"])), ("large", int(lc["n_large"]))):
        els = []
        for i in range(reps):
            sc, st = rng.binomial(n_arm, p_c), rng.binomial(n_arm, p_t_alt)
            res = bayesian.bayes_binary(
                int(st), int(n_arm), int(sc), int(n_arm), alpha=alpha, n_draws=n_draws, seed=seed + i
            )
            els.append(res.expected_loss_treatment)
        length_binary[label] = {
            "n_per_arm": n_arm,
            "mean_expected_loss_treatment": float(np.mean(els)),
            "sd_expected_loss_treatment": float(np.std(els, ddof=1)),
        }

    # --- Normal-Normal ---
    b_cont = bcfg["continuous"]
    mu_c = float(b_cont["mu_control"])
    sigma = float(b_cont["sigma"])
    n_cont = int(b_cont["n_per_arm"])
    delta_cont = float(b_cont["delta"])
    cont_results: dict[str, Any] = {}
    for shade, mu_t in (("null", mu_c), ("alternative", mu_c + delta_cont)):
        recs = []
        for i in range(reps):
            y_c = rng.normal(mu_c, sigma, size=n_cont)
            y_t = rng.normal(mu_t, sigma, size=n_cont)
            res = bayesian.bayes_normal(y_t, y_c, alpha=alpha, n_draws=n_draws, seed=seed + i)
            true_diff = (mu_t - mu_c) if shade == "alternative" else 0.0
            recs.append(
                {
                    "prob": res.probability_treat_better,
                    "el_treat": res.expected_loss_treatment,
                    "el_control": res.expected_loss_control,
                    "cover": res.ci_lower <= true_diff <= res.ci_upper,
                }
            )
        cont_results[shade] = summarize(
            recs, reps, delta_cont if shade == "alternative" else 0.0
        )

    return {
        "config": {
            "reps": reps,
            "alpha": alpha,
            "n_draws": n_draws,
            "prob_threshold": prob_threshold,
            "binary": {
                "p_control": p_c,
                "p_treatment_alt": p_t_alt,
                "n_per_arm": n_bin,
            },
            "continuous": {
                "mu_control": mu_c,
                "sigma": sigma,
                "n_per_arm": n_cont,
                "delta": delta_cont,
            },
        },
        "binary": bin_results,
        "continuous": cont_results,
        "expected_loss_length_comparison_binary": length_binary,
        "pass_null_calibration": bool(
            abs(bin_results["null"]["prob_better_mean"] - 0.5) <= 0.06
            and abs(bin_results["null"]["cri_coverage"] - (1 - alpha)) <= 0.05
            and abs(cont_results["null"]["prob_better_mean"] - 0.5) <= 0.06
            and abs(cont_results["null"]["cri_coverage"] - (1 - alpha)) <= 0.05
        ),
        "pass_expected_loss_shrinks": bool(
            length_binary["large"]["mean_expected_loss_treatment"]
            < length_binary["small"]["mean_expected_loss_treatment"]
        ),
    }


# ---------------------------------------------------------------------------
# 5. Sequential peeking validation (headline CV claim c)
# ---------------------------------------------------------------------------

def run_sequential_peeking(cfg: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    scfg = cfg["sequential_peeking"]
    seed = int(scfg.get("seed", cfg["seed"]) if seed is None else seed)
    rng = np.random.default_rng(seed)
    k = int(scfg["looks"])
    alpha = float(scfg["alpha"])
    reps = int(scfg["reps"])
    target_fixed_power = float(scfg["target_fixed_power"])
    spending = str(scfg.get("spending", "obf"))

    t = np.arange(1, k + 1, dtype=float) / k
    dt = np.diff(np.concatenate([[0.0], t]))
    sqrt_dt = np.sqrt(dt)
    sqrt_t = np.sqrt(t)

    # Pre-registered drift so the fixed-horizon final-look test has power
    # `target_fixed_power`: z_final ~ N(drift, 1).
    z_alpha = float(stats.norm.ppf(1 - alpha / 2))
    z_power = float(stats.norm.ppf(target_fixed_power))
    drift = z_alpha + z_power

    bounds = sequential.sequential_boundaries(k, alpha=alpha, spending=spending)
    bound_z = np.asarray(bounds.boundary_z, dtype=float)
    z_crit = z_alpha

    def simulate(drift_value: float) -> tuple[np.ndarray, np.ndarray]:
        incr = rng.normal(
            loc=drift_value * dt[None, :],
            scale=sqrt_dt[None, :],
            size=(reps, k),
        )
        x = np.cumsum(incr, axis=1)
        z = x / sqrt_t[None, :]
        return z, incr

    z_h0, _ = simulate(0.0)
    z_h1, _ = simulate(drift)

    # Strategy A: naive always-peek, reject at first |z| >= z_{1-alpha/2}.
    always_h0 = np.any(np.abs(z_h0) >= z_crit, axis=1)
    always_fp = float(always_h0.mean())

    # Strategy B: O'Brien-Fleming Lan-DeMets boundaries.
    obf_h0 = np.any(np.abs(z_h0) >= bound_z[None, :], axis=1)
    obf_fwer = float(obf_h0.mean())
    obf_h1 = np.any(np.abs(z_h1) >= bound_z[None, :], axis=1)
    seq_power = float(obf_h1.mean())
    # Naive peeking power under H1 for context.
    always_power = float(np.any(np.abs(z_h1) >= z_crit, axis=1).mean())
    fixed_reject_h1 = np.abs(z_h1[:, -1]) >= z_crit
    fixed_power_emp = float(fixed_reject_h1.mean())

    power_cost_pp = 100.0 * (target_fixed_power - seq_power)
    paired_cost = np.where(fixed_reject_h1, 1.0, 0.0) - np.where(obf_h1, 1.0, 0.0)
    empirical_cost_pp = 100.0 * (fixed_power_emp - seq_power)
    empirical_cost_se_pp = float(
        100.0 * np.std(paired_cost, ddof=1) / np.sqrt(reps)
    )

    analytic_always = sequential.always_peek_false_positive_rate(k, alpha=alpha)
    analytic_obf = sequential.boundary_crossing_probability(bounds.boundary_z)
    # Analytic fixed-horizon power (normal approximation) for reference.
    analytic_fixed_power = float(stats.norm.sf(z_crit - drift) + stats.norm.cdf(-z_crit - drift))

    target_always = 0.18
    target_cost_pp = 6.0
    return {
        "looks": k,
        "alpha": alpha,
        "spending": spending,
        "reps": reps,
        "seed": seed,
        "information_fractions": [float(x) for x in t],
        "drift": float(drift),
        "nominal_fp": float(alpha),
        "target_fixed_power": target_fixed_power,
        "fixed_power_nominal": target_fixed_power,
        "fixed_power_empirical": fixed_power_emp,
        "fixed_power_se": _mc_se(fixed_power_emp, reps),
        "fixed_power_analytic": analytic_fixed_power,
        "always_peek_fp": always_fp,
        "always_peek_fp_se": _mc_se(always_fp, reps),
        "always_peek_power": always_power,
        "always_peek_power_se": _mc_se(always_power, reps),
        "always_peek_analytic": float(analytic_always),
        "obf_fwer": obf_fwer,
        "obf_fwer_se": _mc_se(obf_fwer, reps),
        "obf_fwer_analytic_boundaries": float(analytic_obf),
        "sequential_power": seq_power,
        "sequential_power_se": _mc_se(seq_power, reps),
        "power_cost_pp": float(power_cost_pp),
        "power_cost_pp_se": float(100.0 * _mc_se(seq_power, reps)),
        "empirical_power_cost_pp": float(empirical_cost_pp),
        "empirical_power_cost_pp_se": empirical_cost_se_pp,
        "always_peek_fp_se_required": _mc_se(always_fp, reps),
        "always_peek_target": target_always,
        "always_peek_minus_target": float(always_fp - target_always),
        "power_cost_target_pp": target_cost_pp,
        "power_cost_minus_target_pp": float(power_cost_pp - target_cost_pp),
        "obf_boundaries_z": [float(x) for x in bound_z],
        "obf_boundary_p": [float(x) for x in bounds.boundary_p],
        "obf_cumulative_alpha_spent": [float(x) for x in bounds.cumulative_alpha_spent],
        "pass_fwer_calibrated": bool(abs(obf_fwer - alpha) <= max(0.01, 3 * _mc_se(alpha, reps))),
        "se_formula": "sqrt(p*(1-p)/reps)",
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def save_figures(results: dict[str, Any], figures_dir: str | Path) -> list[str]:
    """Render validation figures from results and save PNGs into ``figures_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    # --- Figure 1: power grid calibration ---
    grid = results["power_grid"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    colors = {"binary": "#1f77b4", "continuous": "#d62728"}
    for metric in ("binary", "continuous"):
        rows = [r for r in grid if r["metric"] == metric]
        if not rows:
            continue
        c = colors[metric]
        axes[0].scatter(
            [r["target_power"] for r in rows],
            [r["achieved_power"] for r in rows],
            s=16,
            alpha=0.55,
            color=c,
            label=f"{metric} (n={len(rows)})",
        )
        axes[1].scatter(
            [r["alpha"] for r in rows],
            [r["type1_error"] for r in rows],
            s=16,
            alpha=0.55,
            color=c,
            label=metric,
        )
        axes[2].scatter(
            [1 - r["alpha"] for r in rows],
            [r["ci_coverage"] for r in rows],
            s=16,
            alpha=0.55,
            color=c,
            label=metric,
        )
    axes[0].plot([0.45, 0.95], [0.45, 0.95], "k--", lw=1, label="y = x")
    axes[0].fill_between([0.45, 0.95], [0.42, 0.92], [0.48, 0.98], color="gray", alpha=0.12)
    axes[0].set_xlabel("Target power")
    axes[0].set_ylabel("Empirical power")
    axes[0].set_title("Achieved vs requested power")
    axes[0].legend(fontsize=7, frameon=False)

    axes[1].plot([0.0, 0.11], [0.0, 0.11], "k--", lw=1)
    axes[1].set_xlabel("Nominal alpha")
    axes[1].set_ylabel("Empirical Type I error")
    axes[1].set_title("Type I error calibration")

    axes[2].plot([0.88, 1.0], [0.88, 1.0], "k--", lw=1)
    axes[2].set_xlabel("Nominal coverage 1 - alpha")
    axes[2].set_ylabel("Empirical CI coverage")
    axes[2].set_title("95% CI coverage")
    fig.tight_layout()
    p1 = out / "mc_power_calibration.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: peeking / OBF ---
    seq = results["sequential_peeking"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    ks = np.arange(1, 31)
    z_crit_curve = float(stats.norm.ppf(1 - seq["alpha"] / 2))
    curve = [
        sequential.boundary_crossing_probability(
            [z_crit_curve] * int(kk), grid_size=801, limit=8.0
        )
        for kk in ks
    ]
    axes[0].plot(ks, curve, color="#1f77b4", lw=2, label="Always-peek FP (analytic)")
    axes[0].scatter(
        [seq["looks"]],
        [seq["always_peek_fp"]],
        color="#d62728",
        zorder=5,
        label=f"Measured K={seq['looks']} ({seq['always_peek_fp']*100:.1f}%)",
    )
    axes[0].axhline(seq["nominal_fp"], color="black", ls="--", lw=1, label="Nominal 5%")
    axes[0].axhline(seq["obf_fwer"], color="green", ls=":", lw=1.5,
                    label=f"OBF FWER ({seq['obf_fwer']*100:.1f}%)")
    axes[0].set_xlabel("Number of equally spaced looks K")
    axes[0].set_ylabel("Probability of false positive under H0")
    axes[0].set_title("Peeking inflates false positives; OBF restores control")
    axes[0].legend(fontsize=7, frameon=False)

    labels = ["Always-peek FP", "OBF FWER", "Fixed-horizon power", "OBF power"]
    vals = [
        seq["always_peek_fp"] * 100,
        seq["obf_fwer"] * 100,
        seq["fixed_power_nominal"] * 100,
        seq["sequential_power"] * 100,
    ]
    bar_colors = ["#d62728", "#2ca02c", "#7f7f7f", "#9467bd"]
    bars = axes[1].bar(labels, vals, color=bar_colors)
    for bar, val in zip(bars, vals, strict=True):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=8)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Percent")
    axes[1].set_title(
        f"O'Brien-Fleming: FWER control at {seq['power_cost_pp']:.1f} pp power cost"
    )
    axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    p2 = out / "mc_peeking.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    return [str(p1), str(p2)]


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------

def run_validation(
    config_path: str | Path = "configs/mc.yaml",
    fast: bool = False,
    seed: int | None = None,
    out_path: str | Path | None = None,
    figures_dir: str | Path | None = "figures",
    make_figures: bool = True,
) -> dict[str, Any]:
    """Run all validation experiments and optionally write JSON + figures."""
    t0 = time.perf_counter()
    cfg_full = load_config(config_path)
    cfg = fast_config(cfg_full) if fast else copy.deepcopy(cfg_full)
    with open(config_path, "rb") as fh:
        cfg_sha = hashlib.sha256(fh.read()).hexdigest()

    if seed is not None:
        cfg["seed"] = int(seed)
        cfg["sequential_peeking"]["seed"] = int(seed) + 1984

    power_rows = run_power_grid(cfg)
    grid_summary = {
        "n_cells": len(power_rows),
        "n_pass": int(sum(r["pass"] for r in power_rows)),
        "n_fail": int(sum(not r["pass"] for r in power_rows)),
        "max_abs_type1_deviation": float(
            max(abs(r["type1_error"] - r["alpha"]) for r in power_rows)
        ),
        "mean_abs_type1_deviation": float(
            np.mean([abs(r["type1_error"] - r["alpha"]) for r in power_rows])
        ),
        "max_abs_power_deviation": float(
            max(abs(r["achieved_power"] - r["target_power"]) for r in power_rows)
        ),
        "mean_abs_power_deviation": float(
            np.mean([abs(r["achieved_power"] - r["target_power"]) for r in power_rows])
        ),
        "max_abs_coverage_deviation": float(
            max(abs(r["ci_coverage"] - (1 - r["alpha"])) for r in power_rows)
        ),
        "mean_abs_coverage_deviation": float(
            np.mean([abs(r["ci_coverage"] - (1 - r["alpha"])) for r in power_rows])
        ),
        "failed_cells": [
            {
                "metric": r["metric"],
                "alpha": r["alpha"],
                "target_power": r["target_power"],
                "baseline": r["baseline"],
                "effect_parameter": r["effect_parameter"],
                "type1_error": r["type1_error"],
                "achieved_power": r["achieved_power"],
                "ci_coverage": r["ci_coverage"],
                "pass_type1": r["pass_type1"],
                "pass_power": r["pass_power"],
                "pass_coverage": r["pass_coverage"],
            }
            for r in power_rows
            if not r["pass"]
        ],
    }

    cuped_res = run_cuped_validation(cfg)
    ratio_res = run_ratio_validation(cfg)
    bayes_res = run_bayesian_validation(cfg)
    seq_res = run_sequential_peeking(cfg)

    results: dict[str, Any] = {
        "run": {
            "git_sha": _git_sha(),
            "timestamp": datetime.now(UTC).isoformat(),
            "seed": int(cfg["seed"]),
            "fast_mode": bool(fast),
            "python": platform.python_version(),
            "config_file": str(config_path),
            "config_sha256": cfg_sha,
            "runtime_seconds": None,
        },
        "config": {
            "effective": cfg,
            "preregistered_file": str(config_path),
            "mode": "fast" if fast else "full",
        },
        "power_grid": power_rows,
        "power_grid_summary": grid_summary,
        "cuped": cuped_res,
        "ratio": ratio_res,
        "bayesian": bayes_res,
        "sequential_peeking": seq_res,
        "pass_flags": {
            "power_grid_all_cells": bool(grid_summary["n_fail"] == 0),
            "cuped": cuped_res["pass"],
            "ratio": bool(
                ratio_res["pass_type1"]
                and ratio_res["pass_coverage"]
                and ratio_res["pass_bootstrap_se"]
            ),
            "bayesian": bool(
                bayes_res["pass_null_calibration"] and bayes_res["pass_expected_loss_shrinks"]
            ),
            "sequential_fwer": bool(seq_res["pass_fwer_calibrated"]),
        },
    }

    if make_figures and figures_dir is not None:
        figs = save_figures(results, figures_dir)
        results["figures"] = figs
    results["run"]["runtime_seconds"] = float(time.perf_counter() - t0)
    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    return results
