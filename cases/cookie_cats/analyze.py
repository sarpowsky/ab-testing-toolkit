"""Cookie Cats A/B test analysis pipeline (writes ``results/cookie_cats.json``).

Analysis plan
-------------
- Arms: ``gate_30`` = control (current gate at level 30), ``gate_40`` =
  treatment (gate moved to level 40).  All effects are treatment − control.
- Family of three primary metrics: ``retention_1`` (binary), ``retention_7``
  (binary), ``sum_gamerounds`` (continuous, heavily right-skewed).
- SRM check: Pearson chi-square goodness of fit against 50/50 allocation at
  α = 0.05 (exact p reported).
- Binary metrics: pooled two-proportion z-test, unpooled Wald 95% CI
  (Newcombe hybrid Wilson CI and Fisher exact p reported as robustness),
  observed power and detectable MDE at the observed sample size.
- ``sum_gamerounds``: Welch t-test, bootstrap 95% CI for the mean difference,
  Mann–Whitney U with Hodges–Lehmann shift/CI and outlier-exclusion
  sensitivity (pre-registered cutoff > 10,000 rounds).
- Multiplicity: Holm step-down across the three primary metrics (BH reported
  as sensitivity), conclusions based on Holm-adjusted p-values.
- Recommendation rule encoded from results: ship ``gate_40`` only if no primary
  retention metric shows significant harm after Holm correction, all primary
  retention point estimates are non-negative, and at least one shows a
  significant positive lift after Holm correction.  Any flagged SRM is
  reported as a caveat in the recommendation.

Every number in the JSON and report is computed here from the loaded CSV; no
results are hard-coded.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from cases.cookie_cats import data as cc_data
from experimentkit import __version__, multiplicity, power, srm, stats

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "cookie_cats.yaml"


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def analyze_binary_metric(
    df: pd.DataFrame,
    column: str,
    treatment: str,
    control: str,
    alpha: float = 0.05,
    power_target: float = 0.80,
) -> dict[str, Any]:
    """Analyse a binary outcome (e.g. retention) with treatment − control direction."""
    arm_c = df.loc[df["version"] == control, column].astype(bool)
    arm_t = df.loc[df["version"] == treatment, column].astype(bool)
    n_c, n_t = int(arm_c.size), int(arm_t.size)
    x_c, x_t = int(arm_c.sum()), int(arm_t.sum())
    res = stats.two_proportion_test(x_t, n_t, x_c, n_c, alpha=alpha)
    ratio = n_t / n_c
    mde = power.min_detectable_effect_proportion(
        p1=res.rate_control,
        n_per_arm=n_c,
        alpha=alpha,
        power=power_target,
        ratio=ratio,
    )
    obs_power = stats.power_for_observed(effect=res.diff, se=res.se_unpooled, alpha=alpha)
    fisher_p = float(
        sps.fisher_exact([[x_t, n_t - x_t], [x_c, n_c - x_c]], alternative="two-sided").pvalue
    )
    return {
        "type": "binary",
        "metric": column,
        "n_control": n_c,
        "n_treatment": n_t,
        "events_control": x_c,
        "events_treatment": x_t,
        "rate_control": res.rate_control,
        "rate_treatment": res.rate_treatment,
        "diff": res.diff,
        "diff_pp": res.diff_pp,
        "relative_lift": res.relative_lift,
        "se_unpooled": res.se_unpooled,
        "se_pooled": res.se_pooled,
        "z_stat": res.z_stat,
        "p_raw": res.p_value,
        "ci": [res.ci_lower, res.ci_upper],
        "ci_lower": res.ci_lower,
        "ci_upper": res.ci_upper,
        "newcombe_ci": [res.newcombe_ci_lower, res.newcombe_ci_upper],
        "relative_lift_ci": [res.relative_lift_ci_lower, res.relative_lift_ci_upper],
        "fisher_p_value": fisher_p,
        "target_power": float(power_target),
        "mde_absolute": float(mde.mde),
        "mde_relative": float(mde.mde_relative),
        "observed_power": float(obs_power.achieved_power),
        "observed_z_posthoc": float(obs_power.z_stat),
    }


def analyze_continuous_metric(
    df: pd.DataFrame,
    column: str,
    treatment: str,
    control: str,
    alpha: float = 0.05,
    power_target: float = 0.80,
    bootstrap_reps: int = 2000,
    seed: int = 42,
    include_bootstrap: bool = True,
) -> dict[str, Any]:
    """Analyse a continuous outcome with Welch t-test, bootstrap, Mann–Whitney."""
    y_t = df.loc[df["version"] == treatment, column].astype(float).to_numpy()
    y_c = df.loc[df["version"] == control, column].astype(float).to_numpy()
    n_t, n_c = int(y_t.size), int(y_c.size)
    res = stats.two_sample_mean_test(y_t, y_c, alpha=alpha, equal_var=False, mannwhitney=True)
    ratio = n_t / n_c
    # Pooled SD for MDE planning.
    sp2 = ((n_t - 1) * res.sd_treatment**2 + (n_c - 1) * res.sd_control**2) / (
        n_t + n_c - 2
    )
    sigma_pooled = float(np.sqrt(sp2))
    mde = power.min_detectable_effect_mean(
        sigma=sigma_pooled,
        n_per_arm=n_c,
        alpha=alpha,
        power=power_target,
        ratio=ratio,
        baseline=res.mean_control,
    )
    obs_power = stats.power_for_observed(effect=res.diff, se=res.se, alpha=alpha)

    boot_dict: dict[str, Any] | None = None
    if include_bootstrap:
        boot = stats.bootstrap_ci(
            lambda a, b: float(np.mean(a) - np.mean(b)),
            (y_t, y_c),
            reps=bootstrap_reps,
            seed=seed,
            alpha=alpha,
            paired=False,
        )
        boot_dict = boot.to_dict()

    return {
        "type": "continuous",
        "metric": column,
        "n_control": n_c,
        "n_treatment": n_t,
        "mean_control": res.mean_control,
        "mean_treatment": res.mean_treatment,
        "median_control": float(np.median(y_c)),
        "median_treatment": float(np.median(y_t)),
        "sd_control": res.sd_control,
        "sd_treatment": res.sd_treatment,
        "sigma_pooled": sigma_pooled,
        "diff": res.diff,
        "relative_lift": res.relative_lift,
        "se": res.se,
        "df": res.df,
        "t_stat": res.t_stat,
        "p_raw": res.p_value,
        "ci": [res.ci_lower, res.ci_upper],
        "ci_lower": res.ci_lower,
        "ci_upper": res.ci_upper,
        "relative_lift_ci": [res.relative_lift_ci_lower, res.relative_lift_ci_upper],
        "bootstrap_ci": boot_dict,
        "mannwhitney_p_value": res.mannwhitney_p_value,
        "hodges_lehmann_estimate": res.hodges_lehmann_estimate,
        "mannwhitney_ci": [res.mannwhitney_ci_lower, res.mannwhitney_ci_upper],
        "target_power": float(power_target),
        "mde_absolute": float(mde.mde),
        "mde_relative": float(mde.mde_relative),
        "observed_power": float(obs_power.achieved_power),
    }


def outlier_summary(
    df: pd.DataFrame, threshold: float, treatment: str, control: str
) -> dict[str, Any]:
    """Summarise extreme values and return the pre-registered exclusion mask."""
    sg = df["sum_gamerounds"].astype(float)
    mask = sg > threshold
    excluded = df.loc[mask, ["userid", "version", "sum_gamerounds", "retention_1", "retention_7"]]
    arm_max = {
        str(arm): int(group["sum_gamerounds"].max())
        for arm, group in df.groupby("version")
    }
    return {
        "rule": f"sum_gamerounds > {threshold:g}",
        "threshold": float(threshold),
        "rationale": (
            "More than 10,000 rounds in the first 14 days (>~714/day) is treated as "
            "an implausible single-user extreme; rule fixed in configs/cookie_cats.yaml."
        ),
        "n_flagged": int(mask.sum()),
        "share_flagged": float(mask.mean()),
        "max_by_arm": arm_max,
        "excluded_rows": [
            {
                "userid": int(row.userid),
                "version": str(row.version),
                "sum_gamerounds": int(row.sum_gamerounds),
                "retention_1": bool(row.retention_1),
                "retention_7": bool(row.retention_7),
            }
            for row in excluded.itertuples(index=False)
        ],
    }


def build_recommendation(
    metrics: dict[str, dict[str, Any]],
    primary_retention: list[str],
    srm_block: dict[str, Any],
    treatment: str,
    control: str,
) -> tuple[str, dict[str, Any], list[str]]:
    """Apply the pre-declared decision rule and render a stakeholder recommendation."""
    harm_metrics = [
        m for m in primary_retention if metrics[m]["diff"] < 0 and metrics[m]["reject_holm"]
    ]
    gain_metrics = [
        m for m in primary_retention if metrics[m]["diff"] > 0 and metrics[m]["reject_holm"]
    ]
    all_non_negative = all(metrics[m]["diff"] >= 0 for m in primary_retention)
    ship = bool((not harm_metrics) and bool(gain_metrics) and all_non_negative)
    rule = (
        "Ship treatment only if no primary retention metric shows statistically "
        "significant harm after Holm correction, all primary retention point "
        "estimates are non-negative, and at least one shows a significant positive "
        "lift after Holm correction."
    )
    r7 = metrics.get("retention_7", metrics[primary_retention[-1]])
    r1 = metrics.get("retention_1", metrics[primary_retention[0]])

    def _fmt(metric: dict[str, Any]) -> str:
        return (
            f"{metric['diff_pp']:+.2f} pp (control {metric['rate_control']*100:.2f}% vs "
            f"treatment {metric['rate_treatment']*100:.2f}%; raw p={metric['p_raw']:.4f}, "
            f"Holm p={metric['p_holm']:.4f})"
        )

    if ship:
        head = (
            f"Ship {treatment} (move the gate to level 40). "
            f"Primary retention results do not show significant harm after Holm correction "
            f"and include a significant positive lift: retention_1 {_fmt(r1)}; "
            f"retention_7 {_fmt(r7)}."
        )
    else:
        if harm_metrics:
            harm_text = "; ".join(
                f"{m} {metrics[m]['diff_pp']:+.2f} pp (Holm p={metrics[m]['p_holm']:.4f})"
                for m in harm_metrics
            )
            other_metrics = [m for m in primary_retention if m not in harm_metrics]
            other_text = ""
            if other_metrics:
                other_text = " Other primary retention metric(s): " + "; ".join(
                    f"{m} {metrics[m]['diff_pp']:+.2f} pp (Holm p={metrics[m]['p_holm']:.4f})"
                    for m in other_metrics
                ) + "."
            head = (
                f"Do not ship {treatment} based on this readout; keep the current gate at "
                f"level 30 ({control}). After Holm correction across the three-metric family, "
                f"{harm_text} shows statistically significant harm to retention.{other_text} "
                "The negative retention point estimates support keeping the current gate."
            )
        else:
            head = (
                f"Keep the gate at level 30 ({control}) for now: there is not enough "
                f"Holm-corrected evidence of a positive retention benefit from {treatment} "
                f"(retention_1 {_fmt(r1)}; retention_7 {_fmt(r7)})."
            )

    caveats: list[str] = []
    if srm_block["srm_detected"]:
        caveat_sentence = (
            f"SRM caveat (recommendation is conditional on an assignment/logging audit): "
            f"the allocation check flags a sample-ratio mismatch "
            f"(chi-square={srm_block['chi2_stat']:.2f}, p={srm_block['p_value']:.4f}; "
            f"observed {srm_block['labels'][1]} share "
            f"{srm_block['observed_proportions'][1]*100:.3f}% vs expected "
            f"{srm_block['expected_ratios'][1]*100:.1f}%, a "
            f"{srm_block['max_arm_share_deviation_pp']:.3f} pp arm-share deviation). "
            "The imbalance is small but statistically detectable; audit assignment/logging "
            "pipelines before acting on this result, and re-run the experiment if the audit "
            "finds a problem."
        )
    else:
        caveat_sentence = (
            f"SRM check passed (chi-square={srm_block['chi2_stat']:.2f}, "
            f"p={srm_block['p_value']:.4f}); no allocation imbalance flagged."
        )
    recommendation = f"{head} {caveat_sentence}"

    caveats.append(caveat_sentence)
    caveats.append(
        "sum_gamerounds is heavily right-skewed (median far below the mean, with a single "
        "extreme outlier in gate_30 documented in results/cookie_cats.json); mean-difference "
        "inference relies on Welch + bootstrap and is checked with Mann-Whitney and outlier "
        "exclusion."
    )
    caveats.append(
        "CUPED and ratio metrics are not applicable to this public dataset (no "
        "pre-experiment covariate or per-user denominator is released); analysis uses "
        "user-level outcomes only."
    )
    caveats.append(
        "The dataset covers 14 days post-install and a single gate placement; it does "
        "not include monetisation or long-term retention beyond day 7."
    )

    decision = {
        "ship_gate_40": ship,
        "recommended_arm": treatment if ship else control,
        "rule": rule,
        "harm_metrics": harm_metrics,
        "gain_metrics": gain_metrics,
        "all_primary_retention_non_negative": bool(all_non_negative),
        "srm_flagged": bool(srm_block["srm_detected"]),
        "conditional_on_srm_audit": bool(srm_block["srm_detected"]),
    }
    return recommendation, decision, caveats


def _compute_multiplicity(
    metrics: dict[str, dict[str, Any]],
    order: list[str],
    alpha: float,
) -> tuple[multiplicity.MultiplicityResult, multiplicity.MultiplicityResult]:
    raw_p = [float(metrics[m]["p_raw"]) for m in order]
    holm_res = multiplicity.holm(raw_p, alpha=alpha, labels=order)
    bh_res = multiplicity.benjamini_hochberg(raw_p, alpha=alpha, labels=order)
    for i, name in enumerate(order):
        metrics[name]["p_holm"] = float(holm_res.adjusted_p_values[i])
        metrics[name]["reject_holm"] = bool(holm_res.reject[i])
        metrics[name]["p_bh"] = float(bh_res.adjusted_p_values[i])
        metrics[name]["reject_bh"] = bool(bh_res.reject[i])
        metrics[name]["reject_raw"] = bool(raw_p[i] <= alpha)
    return holm_res, bh_res


def run_analysis(
    config_path: str | Path | None = None,
    data_path: str | Path | None = None,
    out_path: str | Path | None = None,
    bootstrap_reps: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run the complete Cookie Cats analysis and save ``results/cookie_cats.json``."""
    t0 = time.perf_counter()
    config_file = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    cfg = cc_data.load_case_config(config_file)
    data_cfg = cfg["dataset"]
    acfg = cfg["analysis"]
    df = cc_data.load_cookie_cats(path=data_path, config_path=config_file, verify_checksum=True)
    quality = cc_data.validate_cookie_cats(
        df,
        expected_rows=data_cfg.get("expected_rows"),
        expected_columns=data_cfg.get("expected_columns"),
    )

    treatment = str(acfg["treatment"])
    control = str(acfg["control"])
    alpha = float(acfg["alpha"])
    srm_alpha = float(acfg["srm_alpha"])
    power_target = float(acfg.get("power_target", 0.80))
    boot_reps = int(bootstrap_reps if bootstrap_reps is not None else acfg.get("bootstrap_reps", 2000))
    seed_val = int(seed if seed is not None else acfg.get("seed", 42))
    metric_order = list(acfg["metrics"])
    primary_retention = list(acfg["primary_retention_metrics"])

    # --- SRM check (data-quality gate) ---
    counts_by_arm = df["version"].value_counts().to_dict()
    srm_input = {
        str(arm): int(counts_by_arm.get(arm, 0)) for arm in (control, treatment)
    }
    srm_res = srm.srm_check(srm_input, expected_ratios=[0.5, 0.5], alpha=srm_alpha)
    srm_block = srm_res.to_dict()
    max_dev_pp = max(
        abs(prop - ratio) * 100
        for prop, ratio in zip(srm_res.observed_proportions, srm_res.expected_ratios, strict=True)
    )
    srm_block["max_arm_share_deviation_pp"] = float(max_dev_pp)
    srm_block["absolute_difference_counts"] = int(abs(srm_input[treatment] - srm_input[control]))
    srm_block["share_difference_pp"] = float(
        100.0 * abs(srm_input[treatment] - srm_input[control]) / srm_res.total
    )
    srm_block["interpretation"] = (
        "p < srm_alpha flags a deviation from the intended 50/50 allocation. "
        "A flagged SRM warrants caution about assignment/logging integrity and is "
        "carried into the recommendation as a caveat; the p-value and absolute "
        "imbalance are both reported."
    )

    # --- Primary metrics ---
    metrics: dict[str, dict[str, Any]] = {}
    for name in metric_order:
        if name in ("retention_1", "retention_7"):
            metrics[name] = analyze_binary_metric(
                df, name, treatment, control, alpha=alpha, power_target=power_target
            )
        elif name == "sum_gamerounds":
            metrics[name] = analyze_continuous_metric(
                df,
                name,
                treatment,
                control,
                alpha=alpha,
                power_target=power_target,
                bootstrap_reps=boot_reps,
                seed=seed_val,
                include_bootstrap=True,
            )
        else:
            raise ValueError(f"unsupported metric in config: {name}")

    holm_res, bh_res = _compute_multiplicity(metrics, metric_order, alpha)

    # --- Outlier sensitivity for sum_gamerounds ---
    threshold = float(data_cfg.get("extreme_outlier_min_rounds", 10000))
    outlier_info = outlier_summary(df, threshold, treatment, control)
    df_clean = df.loc[df["sum_gamerounds"] <= threshold].copy()
    metric_clean = analyze_continuous_metric(
        df_clean,
        "sum_gamerounds",
        treatment,
        control,
        alpha=alpha,
        power_target=power_target,
        bootstrap_reps=boot_reps,
        seed=seed_val,
        include_bootstrap=True,
    )
    # Re-run Holm across family with the outlier-excluded gamerounds p-value.
    p_clean = [
        metric_clean["p_raw"] if m == "sum_gamerounds" else metrics[m]["p_raw"]
        for m in metric_order
    ]
    holm_clean = multiplicity.holm(p_clean, alpha=alpha, labels=metric_order)
    metric_clean["p_holm"] = float(holm_clean.adjusted_p_values[metric_order.index("sum_gamerounds")])
    metric_clean["reject_holm"] = bool(holm_clean.reject[metric_order.index("sum_gamerounds")])
    metric_clean["reject_raw"] = bool(metric_clean["p_raw"] <= alpha)

    # Robust family using Mann-Whitney p for sum_gamerounds.
    p_mw = [
        metrics[m]["mannwhitney_p_value"] if m == "sum_gamerounds" else metrics[m]["p_raw"]
        for m in metric_order
    ]
    holm_mw = multiplicity.holm(p_mw, alpha=alpha, labels=metric_order)

    sensitivity = {
        "outlier_exclusion": {
            "outlier_detection": outlier_info,
            "metric_without_outlier": metric_clean,
            "family_holm_without_outlier": holm_clean.to_dict(),
            "conclusions": {
                "direction_same": bool(
                    np.sign(metric_clean["diff"]) == np.sign(metrics["sum_gamerounds"]["diff"])
                ),
                "raw_significance_same": bool(
                    (metric_clean["p_raw"] < alpha)
                    == (metrics["sum_gamerounds"]["p_raw"] < alpha)
                ),
                "mean_shift_with_outlier": float(metrics["sum_gamerounds"]["diff"]),
                "mean_shift_without_outlier": float(metric_clean["diff"]),
            },
        },
        "mannwhitney_robustness": {
            "sum_gamerounds_mannwhitney_p": float(
                metrics["sum_gamerounds"]["mannwhitney_p_value"]
            ),
            "hodges_lehmann_estimate": float(
                metrics["sum_gamerounds"]["hodges_lehmann_estimate"]
            ),
            "mannwhitney_ci": metrics["sum_gamerounds"]["mannwhitney_ci"],
            "family_holm_using_mannwhitney": holm_mw.to_dict(),
        },
        "srm_sensitivity_note": (
            f"Allocation imbalance is {srm_block['max_arm_share_deviation_pp']:.3f} pp from the "
            f"50% arm share (p={srm_block['p_value']:.4f}); conclusions are based on the "
            "observed randomised arms and should be read with the SRM caveat."
        ),
    }

    # --- Recommendation ---
    recommendation, decision, caveats = build_recommendation(
        metrics, primary_retention, srm_block, treatment, control
    )

    config_bytes = config_file.read_bytes() if config_file.exists() else b""
    data_file = Path(data_path) if data_path is not None else ROOT / data_cfg["raw_path"]
    data_sha = cc_data.sha256_file(data_file) if data_file.exists() else None

    results: dict[str, Any] = {
        "run": {
            "git_sha": _git_sha(),
            "timestamp": datetime.now(UTC).isoformat(),
            "seed": seed_val,
            "library_version": __version__,
            "python": platform.python_version(),
            "config_file": str(config_file),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "data_file": str(data_cfg["raw_path"]),
            "data_sha256": data_sha,
            "runtime_seconds": None,
        },
        "dataset": {
            "name": data_cfg.get("name", "cookie_cats"),
            "title": data_cfg.get("title"),
            "source_page": data_cfg.get("source_page"),
            "license_note": data_cfg.get("license_note"),
            "rows": int(len(df)),
            "groups": quality["group_counts"],
            "treatment": treatment,
            "control": control,
        },
        "data_quality": quality,
        "srm": srm_block,
        "metrics": metrics,
        "multiplicity": {
            "family": metric_order,
            "alpha": alpha,
            "primary_method": "holm",
            "holm": holm_res.to_dict(),
            "benjamini_hochberg_sensitivity": bh_res.to_dict(),
        },
        "sensitivity": sensitivity,
        "power_context": {
            "target_power": power_target,
            "alpha": alpha,
            "metrics": {
                m: {
                    "baseline": metrics[m].get("rate_control", metrics[m].get("mean_control")),
                    "n_control": metrics[m]["n_control"],
                    "n_treatment": metrics[m]["n_treatment"],
                    "observed_effect": metrics[m]["diff"],
                    "observed_relative_effect": metrics[m]["relative_lift"],
                    "mde_absolute": metrics[m]["mde_absolute"],
                    "mde_relative": metrics[m]["mde_relative"],
                    "observed_power_posthoc": metrics[m]["observed_power"],
                }
                for m in metric_order
            },
        },
        "recommendation": recommendation,
        "decision": decision,
        "caveats": caveats,
    }
    results["run"]["runtime_seconds"] = float(time.perf_counter() - t0)

    out_file = Path(out_path) if out_path is not None else ROOT / "results" / "cookie_cats.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results
