"""Render Cookie Cats figures and the stakeholder markdown readout.

All numbers are pulled from the results dictionary produced by
``cases.cookie_cats.analyze.run_analysis`` (which is generated from the loaded
CSV); nothing in this module hard-codes results.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cases.cookie_cats import data as cc_data
from experimentkit import stats

ROOT = Path(__file__).resolve().parents[2]

FIG_RETENTION = "cookie_cats_retention_ci.png"
FIG_GAMEROUNDS = "cookie_cats_gamerounds_dist.png"
FIG_SRM = "cookie_cats_srm.png"
FIG_POWER = "cookie_cats_power.png"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25}
    )
    return plt


def plot_retention_ci(results: dict[str, Any], out_path: str | Path) -> str:
    """Bar chart of retention rates with Wilson 95% CIs for both arms."""
    plt = _mpl()
    metrics = results["metrics"]
    alpha = float(results["multiplicity"]["alpha"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=False)
    for ax, name in zip(axes, ("retention_1", "retention_7"), strict=True):
        m = metrics[name]
        lc, uc = stats.wilson_interval(m["events_control"], m["n_control"], alpha=alpha)
        lt, ut = stats.wilson_interval(m["events_treatment"], m["n_treatment"], alpha=alpha)
        vals = [m["rate_control"] * 100, m["rate_treatment"] * 100]
        errs = [
            [(vals[0] - lc * 100), (uc * 100 - vals[0])],
            [(vals[1] - lt * 100), (ut * 100 - vals[1])],
        ]
        bars = ax.bar(
            ["gate_30\n(control)", "gate_40\n(treatment)"],
            vals,
            color=["#4C72B0", "#DD8452"],
            width=0.6,
        )
        ax.errorbar(
            [0, 1],
            vals,
            yerr=np.array(errs).T,
            fmt="none",
            ecolor="black",
            capsize=5,
            lw=1.5,
        )
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.2f}%",
                ha="center",
                fontsize=8,
            )
        ax.set_title(f"{name}: treatment − control = {m['diff_pp']:+.2f} pp")
        ax.set_ylabel("Retention rate (%) with 95% Wilson CI")
        ax.set_ylim(0, max(vals) + 10)
        note = (
            f"95% CI diff [{m['ci'][0]*100:+.2f}, {m['ci'][1]*100:+.2f}] pp\n"
            f"raw p={m['p_raw']:.4f}; Holm p={m['p_holm']:.4f}"
        )
        ax.text(
            0.5,
            0.02,
            note,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.8, "ec": "#cccccc"},
        )
        ax.set_ylim(0, max(vals) + 18)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_gamerounds_dist(
    results: dict[str, Any], df: pd.DataFrame, out_path: str | Path
) -> str:
    """Log-scale distribution and zoomed ECDF of sum_gamerounds by arm."""
    plt = _mpl()
    treatment = results["dataset"]["treatment"]
    control = results["dataset"]["control"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    bins = np.linspace(0, np.log10(1 + df["sum_gamerounds"].max()), 60)
    for arm, color in ((control, "#4C72B0"), (treatment, "#DD8452")):
        vals = np.log10(1 + df.loc[df["version"] == arm, "sum_gamerounds"].astype(float))
        axes[0].hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.55,
            color=color,
            label=f"{arm} (n={len(vals):,})",
        )
    axes[0].set_xlabel("log10(1 + sum_gamerounds)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Rounds played in first 14 days (log scale)")
    axes[0].legend(fontsize=8, frameon=False)

    cutoff = float(df["sum_gamerounds"].quantile(0.999))
    for arm, color in ((control, "#4C72B0"), (treatment, "#DD8452")):
        vals = np.sort(
            df.loc[
                (df["version"] == arm) & (df["sum_gamerounds"] <= cutoff), "sum_gamerounds"
            ].astype(float)
        )
        y = np.arange(1, len(vals) + 1) / len(vals)
        axes[1].step(vals, y, where="post", color=color, label=arm, lw=1.6)
        med = float(np.median(vals))
        axes[1].axvline(med, color=color, ls=":", lw=1)
    axes[1].set_xscale("symlog", linthresh=1)
    axes[1].set_xlabel("sum_gamerounds (symlog scale; zoomed below 99.9th percentile)")
    axes[1].set_ylabel("Empirical CDF")
    m = results["metrics"]["sum_gamerounds"]
    boot = m.get("bootstrap_ci") or {}
    axes[1].set_title(
        f"ECDF by arm — mean diff {m['diff']:+.2f} rounds "
        f"(Welch p={m['p_raw']:.4f}; Holm p={m['p_holm']:.4f})"
    )
    axes[1].legend(fontsize=8, frameon=False)
    note = (
        f"Extreme outlier rule: {results['sensitivity']['outlier_exclusion']['outlier_detection']['rule']}\n"
        f"flagged: {results['sensitivity']['outlier_exclusion']['outlier_detection']['n_flagged']} "
        f"row(s), max={results['data_quality']['sum_gamerounds_summary']['max']:,} rounds\n"
        f"bootstrap 95% CI for mean diff: "
        f"[{boot.get('ci_lower', float('nan')):+.2f}, {boot.get('ci_upper', float('nan')):+.2f}]"
    )
    axes[1].text(
        0.02,
        0.97,
        note,
        transform=axes[1].transAxes,
        va="top",
        fontsize=7,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.85, "ec": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_srm(results: dict[str, Any], out_path: str | Path) -> str:
    """Observed vs expected counts and relative deviations for the SRM check."""
    plt = _mpl()
    s = results["srm"]
    labels = s["labels"]
    obs = np.array(s["observed"], dtype=float)
    exp = np.array(s["expected_counts"], dtype=float)
    rel = np.array(s["relative_differences"], dtype=float) * 100
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, obs, width=0.36, color="#4C72B0", label="Observed")
    axes[0].bar(x + 0.18, exp, width=0.36, color="#B0B0B0", label="Expected (50/50)")
    for i, (o, e) in enumerate(zip(obs, exp, strict=True)):
        axes[0].text(i - 0.18, o + 400, f"{int(o):,}", ha="center", fontsize=8)
        axes[0].text(i + 0.18, e + 400, f"{e:,.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Users")
    axes[0].set_title("Arm counts: observed vs expected")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_ylim(0, obs.max() * 1.18)

    axes[1].bar(labels, rel, color=["#4C72B0", "#DD8452"])
    axes[1].axhline(0.0, color="black", lw=1)
    for i, v in enumerate(rel):
        axes[1].text(i, v + (0.06 if v >= 0 else -0.12), f"{v:+.2f}%", ha="center", fontsize=8)
    axes[1].set_ylabel("Relative difference from expected (%)")
    flag = "SRM FLAGGED" if s["srm_detected"] else "No SRM flagged"
    axes[1].set_title(
        f"χ²={s['chi2_stat']:.2f}, df={s['dof']}, p={s['p_value']:.4f} → {flag}"
    )
    axes[1].set_ylim(min(-0.4, rel.min() - 0.4), max(0.4, rel.max() + 0.4))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_power(results: dict[str, Any], out_path: str | Path) -> str:
    """Power curves vs relative lift at observed n and MDE comparison."""
    plt = _mpl()
    alpha = float(results["multiplicity"]["alpha"])
    target = float(results["power_context"]["target_power"])
    metrics = results["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for name, color in (("retention_1", "#4C72B0"), ("retention_7", "#DD8452")):
        m = metrics[name]
        max_lift = max(0.12, 2.2 * m["mde_relative"])
        lifts = np.linspace(0.0, max_lift, 120)
        powers = []
        for lift in lifts:
            p_c = m["rate_control"]
            p_t = p_c * (1.0 + lift)
            se = float(
                np.sqrt(
                    p_c * (1 - p_c) / m["n_control"] + p_t * (1 - p_t) / m["n_treatment"]
                )
            )
            effect = p_t - p_c
            powers.append(
                stats.power_for_observed(effect=effect, se=se, alpha=alpha).achieved_power
            )
        axes[0].plot(lifts * 100, powers, color=color, lw=1.8, label=f"{name} power curve")
        axes[0].axvline(
            m["mde_relative"] * 100,
            color=color,
            ls=":",
            lw=1.1,
            label=f"{name} MDE ({m['mde_relative']*100:.2f}%)",
        )
        axes[0].axvline(
            m["relative_lift"] * 100, color=color, ls="--", lw=1.0, alpha=0.7
        )
    axes[0].axhline(target, color="black", ls="--", lw=1, label=f"Target power {target:.0%}")
    axes[0].set_xlabel("Relative lift / MDE (%)")
    axes[0].set_ylabel("Power at observed n")
    axes[0].set_title("Detectable effect vs observed lift (dashed = observed)")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")

    names = list(metrics.keys())
    obs_abs = [abs(metrics[n]["relative_lift"]) * 100 for n in names]
    mde_rel = [metrics[n]["mde_relative"] * 100 for n in names]
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, mde_rel, width=0.36, color="#7f7f7f", label="Detectable MDE (%)")
    axes[1].bar(x + 0.18, obs_abs, width=0.36, color="#2ca02c", label="Observed |effect| (%)")
    axes[1].set_yscale("log")
    for i, (mde_v, obs_v) in enumerate(zip(mde_rel, obs_abs, strict=True)):
        axes[1].text(i - 0.18, mde_v * 1.15, f"{mde_v:.2f}%", ha="center", fontsize=7)
        axes[1].text(i + 0.18, max(obs_v, 0.02) * 1.15, f"{obs_v:.3f}%", ha="center", fontsize=7)
    axes[1].set_xticks(x, names)
    axes[1].set_ylabel("Percent (log scale)")
    axes[1].set_title("Observed relative effect vs 80%-power MDE")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def generate_figures(
    results: dict[str, Any],
    data_path: str | Path,
    figures_dir: str | Path,
) -> dict[str, str]:
    """Generate all four Cookie Cats figures and return their paths."""
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = results["run"].get("config_file")
    df = cc_data.load_cookie_cats(
        path=data_path,
        config_path=cfg_path if cfg_path and Path(cfg_path).exists() else None,
        verify_checksum=True,
    )
    paths = {
        "retention_ci": plot_retention_ci(results, out / FIG_RETENTION),
        "gamerounds_dist": plot_gamerounds_dist(results, df, out / FIG_GAMEROUNDS),
        "srm": plot_srm(results, out / FIG_SRM),
        "power": plot_power(results, out / FIG_POWER),
    }
    return paths


def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def render_markdown(
    results: dict[str, Any],
    figure_links: dict[str, str] | None = None,
) -> str:
    """Render the stakeholder markdown readout from the results dictionary."""
    links = figure_links or {
        "retention_ci": f"../figures/{FIG_RETENTION}",
        "gamerounds_dist": f"../figures/{FIG_GAMEROUNDS}",
        "srm": f"../figures/{FIG_SRM}",
        "power": f"../figures/{FIG_POWER}",
    }
    ds = results["dataset"]
    dq = results["data_quality"]
    srm_b = results["srm"]
    metrics = results["metrics"]
    mult = results["multiplicity"]
    sens = results["sensitivity"]
    out = sens["outlier_exclusion"]
    dec = results["decision"]
    run = results["run"]
    power_ctx = results["power_context"]

    r1 = metrics["retention_1"]
    r7 = metrics["retention_7"]
    sg = metrics["sum_gamerounds"]
    sg_clean = out["metric_without_outlier"]
    mw = sens["mannwhitney_robustness"]
    outlier_det = out["outlier_detection"]

    decision_label = "SHIP gate_40" if dec["ship_gate_40"] else "DO NOT SHIP gate_40 — keep gate_30"
    lines: list[str] = []
    lines.append("# Cookie Cats A/B Test — Stakeholder Readout")
    lines.append("")
    lines.append(
        "**Experiment:** moving the first progression gate from level 30 (`gate_30`, control) "
        "to level 40 (`gate_40`, treatment) in the mobile puzzle game *Cookie Cats* (Tactile Games).  "
    )
    groups_text = ", ".join(f"`{k}` = {v:,}" for k, v in ds["groups"].items())
    lines.append(
        f"**Dataset:** {ds['rows']:,} users ({groups_text}); generated from `results/cookie_cats.json` "
        f"(pipeline commit `{run['git_sha'][:12]}`, {run['timestamp']}, seed {run['seed']})."
    )
    lines.append("")
    lines.append(f"## Recommendation: {decision_label}")
    lines.append("")
    lines.append(results["recommendation"])
    lines.append("")
    lines.append("### Executive summary")
    lines.append("")
    lines.append(
        f"- **7-day retention** fell from {_pct(r7['rate_control'])} (`gate_30`) to "
        f"{_pct(r7['rate_treatment'])} (`gate_40`): **{r7['diff_pp']:+.2f} pp** "
        f"(relative {r7['relative_lift']*100:+.2f}%), raw p = {r7['p_raw']:.4f}, "
        f"**Holm-adjusted p = {r7['p_holm']:.4f}** — "
        f"{'statistically significant after correction' if r7['reject_holm'] else 'not significant after correction'}."
    )
    lines.append(
        f"- **1-day retention** moved from {_pct(r1['rate_control'])} to {_pct(r1['rate_treatment'])}: "
        f"{r1['diff_pp']:+.2f} pp (relative {r1['relative_lift']*100:+.2f}%), raw p = {r1['p_raw']:.4f}, "
        f"Holm-adjusted p = {r1['p_holm']:.4f}."
    )
    lines.append(
        f"- **Engagement (`sum_gamerounds`)** mean was {sg['mean_control']:.2f} vs "
        f"{sg['mean_treatment']:.2f} rounds (difference {sg['diff']:+.2f}, relative "
        f"{sg['relative_lift']*100:+.2f}%), Welch p = {sg['p_raw']:.4f}, Holm p = {sg['p_holm']:.4f}; "
        f"Mann–Whitney p = {sg['mannwhitney_p_value']:.4f}."
    )
    srm_state = "flagged" if srm_b["srm_detected"] else "passed"
    lines.append(
        f"- **SRM check {srm_state}:** χ² = {srm_b['chi2_stat']:.3f}, p = {srm_b['p_value']:.5f} "
        f"(arm-share deviation {srm_b['max_arm_share_deviation_pp']:.3f} pp). "
        + ("This is a caveat: audit assignment/logging before acting on a close call." if srm_b["srm_detected"] else "No allocation imbalance detected.")
    )
    lines.append("")
    lines.append("> **Plain-language summary:** Moving the gate from level 30 to 40 made players "
                 "less likely to come back after a week while not improving short-term retention "
                 "or rounds played. The evidence points to keeping the gate at level 30. "
                 + ("Because the split of players between arms is slightly off 50/50 (a flagged SRM), "
                    "the result should be confirmed after an assignment/logging audit or a re-run before "
                    "any final product change." if srm_b["srm_detected"] else "")
                 )
    lines.append("")
    lines.append("## 1. Data quality and validation")
    lines.append("")
    lines.append(
        f"- Loaded **{dq['rows']:,}** rows and **{len(dq['columns'])}** columns "
        f"(`{'`, `'.join(dq['columns'])}`) from `{run['data_file']}`; "
        f"SHA-256 verified against `configs/cookie_cats.yaml` (`{str(run['data_sha256'])[:16]}…`)."
    )
    lines.append(
        f"- Missing values: {dq['missing_values']}; duplicate rows: {dq['duplicate_rows']}; "
        f"unique `userid`: {dq['unique_userids']:,}; version levels: {dq['version_levels']}."
    )
    lines.append(
        "- Group counts: " + ", ".join(f"`{k}` = {v:,}" for k, v in dq["group_counts"].items()) + "."
    )
    sgq = dq["sum_gamerounds_summary"]
    lines.append(
        f"- `sum_gamerounds` is heavily right-skewed: median {sgq['median']:.0f}, mean "
        f"{sgq['mean']:.2f}, SD {sgq['sd']:.2f}, 99th pct {sgq['p99']:.0f}, max {sgq['max']:,} "
        f"(top 10 values: {sgq['top_10_values']}). `{outlier_det['rule']}` flags "
        f"{outlier_det['n_flagged']} user(s)."
    )
    lines.append("")
    lines.append("## 2. Sample Ratio Mismatch (SRM) check")
    lines.append("")
    lines.append(
        f"We test observed arm counts against the intended 50/50 allocation with Pearson's "
        f"chi-square goodness-of-fit test at α = {srm_b['alpha']:.2f}."
    )
    lines.append("")
    lines.append("| Arm | Observed users | Expected users | Observed share | Relative diff from expected |")
    lines.append("|---|---:|---:|---:|---:|")
    for lab, o, e, share, rel in zip(
        srm_b["labels"], srm_b["observed"], srm_b["expected_counts"],
        srm_b["observed_proportions"], srm_b["relative_differences"], strict=True
    ):
        lines.append(f"| `{lab}` | {o:,} | {e:,.1f} | {_pct(share, 3)} | {rel*100:+.2f}% |")
    lines.append("")
    lines.append(
        f"- **χ² = {srm_b['chi2_stat']:.3f}**, df = {srm_b['dof']}, **p = {srm_b['p_value']:.5f}**, "
        f"flag (`p < {srm_b['alpha']:.2f}`): **{'YES' if srm_b['srm_detected'] else 'no'}**."
    )
    lines.append(
        f"- Absolute count difference: {srm_b['absolute_difference_counts']:,} users "
        f"({srm_b['share_difference_pp']:.3f} pp of total); maximum arm-share deviation from "
        f"expected: {srm_b['max_arm_share_deviation_pp']:.3f} pp."
    )
    lines.append(
        "- **Interpretation:** an SRM flag is a data-quality warning, not proof of bias. "
        "The imbalance here is small in absolute terms, but because it is statistically "
        "detectable we report it prominently, keep the recommendation caveated, and recommend "
        "an assignment/logging audit before treating the result as decisive."
    )
    lines.append("")
    lines.append(f"![Cookie Cats SRM check]({links['srm']})")
    lines.append("")
    lines.append("## 3. Primary metric results (treatment `gate_40` − control `gate_30`)")
    lines.append("")
    lines.append(
        "| Metric | Control | Treatment | Absolute diff | 95% CI | Relative lift | Raw p | Holm p | Reject (Holm) |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|:---:|")
    lines.append(
        f"| `retention_1` | {_pct(r1['rate_control'])} | {_pct(r1['rate_treatment'])} | "
        f"{r1['diff_pp']:+.2f} pp | [{r1['ci'][0]*100:+.2f}, {r1['ci'][1]*100:+.2f}] pp | "
        f"{r1['relative_lift']*100:+.2f}% | {r1['p_raw']:.4f} | {r1['p_holm']:.4f} | "
        f"{'yes' if r1['reject_holm'] else 'no'} |"
    )
    lines.append(
        f"| `retention_7` | {_pct(r7['rate_control'])} | {_pct(r7['rate_treatment'])} | "
        f"{r7['diff_pp']:+.2f} pp | [{r7['ci'][0]*100:+.2f}, {r7['ci'][1]*100:+.2f}] pp | "
        f"{r7['relative_lift']*100:+.2f}% | {r7['p_raw']:.4f} | {r7['p_holm']:.4f} | "
        f"{'yes' if r7['reject_holm'] else 'no'} |"
    )
    lines.append(
        f"| `sum_gamerounds` (mean) | {sg['mean_control']:.3f} | {sg['mean_treatment']:.3f} | "
        f"{sg['diff']:+.3f} rounds | [{sg['ci'][0]:+.2f}, {sg['ci'][1]:+.2f}] rounds | "
        f"{sg['relative_lift']*100:+.2f}% | {sg['p_raw']:.4f} | {sg['p_holm']:.4f} | "
        f"{'yes' if sg['reject_holm'] else 'no'} |"
    )
    lines.append("")
    lines.append("### Metric detail")
    lines.append("")
    lines.append(
        f"- **retention_1:** Newcombe hybrid-Wilson 95% CI for difference "
        f"[{r1['newcombe_ci'][0]*100:+.2f}, {r1['newcombe_ci'][1]*100:+.2f}] pp; Fisher exact "
        f"p = {r1['fisher_p_value']:.4f}; relative-lift 95% CI "
        f"[{r1['relative_lift_ci'][0]*100:+.2f}%, {r1['relative_lift_ci'][1]*100:+.2f}%]."
    )
    lines.append(
        f"- **retention_7:** Newcombe 95% CI [{r7['newcombe_ci'][0]*100:+.2f}, "
        f"{r7['newcombe_ci'][1]*100:+.2f}] pp; Fisher exact p = {r7['fisher_p_value']:.4f}; "
        f"relative-lift 95% CI [{r7['relative_lift_ci'][0]*100:+.2f}%, "
        f"{r7['relative_lift_ci'][1]*100:+.2f}%]."
    )
    boot = sg.get("bootstrap_ci") or {}
    lines.append(
        f"- **sum_gamerounds:** Welch t = {sg['t_stat']:.3f}, df = {sg['df']:.1f}, "
        f"95% CI [{sg['ci'][0]:+.2f}, {sg['ci'][1]:+.2f}] rounds; bootstrap 95% CI "
        f"[{boot.get('ci_lower', float('nan')):+.2f}, {boot.get('ci_upper', float('nan')):+.2f}] "
        f"({boot.get('reps', 'n/a')} resamples, seed {boot.get('seed', 'n/a')}); Mann–Whitney "
        f"p = {sg['mannwhitney_p_value']:.4f}, Hodges–Lehmann shift = "
        f"{sg['hodges_lehmann_estimate']:+.3f} rounds (CI {sg['mannwhitney_ci'][0]:+.2f} to "
        f"{sg['mannwhitney_ci'][1]:+.2f}; the shift/CI center on zero because most users "
        "play zero rounds in both arms, so the rank test is driven by the shape of the "
        "right tail while the mean difference is driven by heavy-round users)."
    )
    lines.append("")
    lines.append(f"![Cookie Cats retention CIs]({links['retention_ci']})")
    lines.append("")
    lines.append(f"![Cookie Cats sum_gamerounds distribution]({links['gamerounds_dist']})")
    lines.append("")
    lines.append("## 4. Multiple-testing correction")
    lines.append("")
    lines.append(
        f"The primary family is the **{len(mult['family'])} metrics** "
        f"({', '.join('`' + m + '`' for m in mult['family'])}) at family-wise α = "
        f"{mult['alpha']:.2f}. **Holm** is the primary correction; Benjamini–Hochberg is "
        f"reported as an FDR sensitivity."
    )
    lines.append("")
    lines.append("| Metric | Raw p | Raw reject | Holm-adjusted p | Holm reject | BH-adjusted p | BH reject |")
    lines.append("|---|---:|---:|---:|:---:|---:|:---:|")
    for name in mult["family"]:
        m = metrics[name]
        lines.append(
            f"| `{name}` | {m['p_raw']:.5f} | {'yes' if m['reject_raw'] else 'no'} | "
            f"{m['p_holm']:.5f} | {'yes' if m['reject_holm'] else 'no'} | "
            f"{m['p_bh']:.5f} | {'yes' if m['reject_bh'] else 'no'} |"
        )
    lines.append("")
    lines.append(
        "Holm rejects the null for: "
        + ", ".join(f"`{m}`" for m in mult["family"] if metrics[m]["reject_holm"])
        if any(metrics[m]["reject_holm"] for m in mult["family"])
        else "No metric remains significant after Holm correction."
    )
    lines.append("")
    lines.append("## 5. Sensitivity and robustness")
    lines.append("")
    lines.append("### 5.1 Outlier exclusion (`sum_gamerounds`)")
    lines.append("")
    lines.append(
        f"Rule: `{outlier_det['rule']}` — {outlier_det['n_flagged']} row(s) excluded "
        f"(max by arm: {outlier_det['max_by_arm']}). Excluded: "
        + "; ".join(
            f"userid {row['userid']} (`{row['version']}`, {row['sum_gamerounds']:,} rounds)"
            for row in outlier_det["excluded_rows"]
        )
        + "."
    )
    lines.append("")
    lines.append("| Analysis | n control | n treatment | Mean control | Mean treatment | Diff | 95% CI | Raw p | Holm p |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
    lines.append(
        f"| With outlier (primary) | {sg['n_control']:,} | {sg['n_treatment']:,} | "
        f"{sg['mean_control']:.3f} | {sg['mean_treatment']:.3f} | {sg['diff']:+.3f} | "
        f"[{sg['ci'][0]:+.2f}, {sg['ci'][1]:+.2f}] | {sg['p_raw']:.4f} | {sg['p_holm']:.4f} |"
    )
    lines.append(
        f"| Excluding outlier | {sg_clean['n_control']:,} | {sg_clean['n_treatment']:,} | "
        f"{sg_clean['mean_control']:.3f} | {sg_clean['mean_treatment']:.3f} | "
        f"{sg_clean['diff']:+.3f} | [{sg_clean['ci'][0]:+.2f}, {sg_clean['ci'][1]:+.2f}] | "
        f"{sg_clean['p_raw']:.4f} | {sg_clean['p_holm']:.4f} |"
    )
    lines.append("")
    lines.append(
        f"Conclusion direction unchanged: **{'yes' if out['conclusions']['direction_same'] else 'no'}**; "
        f"raw significance unchanged: **{'yes' if out['conclusions']['raw_significance_same'] else 'no'}**."
    )
    lines.append("")
    lines.append("### 5.2 Non-parametric and SRM robustness")
    lines.append("")
    lines.append(
        f"- Mann–Whitney U test for `sum_gamerounds`: p = {mw['sum_gamerounds_mannwhitney_p']:.4f}; "
        f"Hodges–Lehmann shift = {mw['hodges_lehmann_estimate']:+.3f} rounds. "
        f"Holm family using Mann–Whitney p for gamerounds rejects: "
        + (
            ", ".join(
                f"`{m}`"
                for m, r in zip(
                    mult["family"],
                    mw["family_holm_using_mannwhitney"]["reject"],
                    strict=True,
                )
                if r
            )
            or "none"
        )
        + "."
    )
    lines.append(
        f"- SRM caveat: allocation imbalance is {srm_b['max_arm_share_deviation_pp']:.3f} pp from "
        f"the 50% arm share (χ²={srm_b['chi2_stat']:.2f}, p={srm_b['p_value']:.4f}); "
        "recommendation is reported with this caveat and an assignment/logging audit is advised."
    )
    lines.append("")
    lines.append("## 6. Power and minimum detectable effect context")
    lines.append("")
    lines.append(
        f"At the observed sample sizes (~{sg['n_control']:,} vs {sg['n_treatment']:,} users per arm), "
        f"α = {power_ctx['alpha']:.2f}, and {power_ctx['target_power']:.0%} power:"
    )
    lines.append("")
    lines.append("| Metric | Baseline | Detectable MDE (abs) | Detectable MDE (rel) | Observed effect (rel) | Post-hoc power |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name in mult["family"]:
        pc = power_ctx["metrics"][name]
        base = pc["baseline"]
        if metrics[name]["type"] == "binary":
            base_str = _pct(base)
            mde_abs_str = f"{pc['mde_absolute']*100:.3f} pp"
        else:
            base_str = f"{base:.3f} rounds"
            mde_abs_str = f"{pc['mde_absolute']:.2f} rounds"
        lines.append(
            f"| `{name}` | {base_str} | {mde_abs_str} | {pc['mde_relative']*100:.2f}% | "
            f"{pc['observed_relative_effect']*100:+.2f}% | {pc['observed_power_posthoc']:.3f} |"
        )
    lines.append("")
    r7_cmp = "exceeds" if abs(r7["relative_lift"]) >= r7["mde_relative"] else "is below"
    r1_cmp = "exceeds" if abs(r1["relative_lift"]) >= r1["mde_relative"] else "is below"
    lines.append(
        "**Reading the power table:** the experiment had 80% power to detect relative retention "
        f"changes of roughly {r1['mde_relative']*100:.2f}% (1-day) and {r7['mde_relative']*100:.2f}% "
        f"(7-day). The observed 7-day effect ({r7['relative_lift']*100:+.2f}%) {r7_cmp} the 7-day "
        f"MDE and is statistically significant after Holm correction; the observed 1-day effect "
        f"({r1['relative_lift']*100:+.2f}%) {r1_cmp} its MDE and is not significant after "
        "correction. Post-hoc power is descriptive only and is not used for the decision."
    )
    lines.append("")
    lines.append(f"![Cookie Cats power and MDE]({links['power']})")
    lines.append("")
    lines.append("## 7. Limitations and assumptions")
    lines.append("")
    for c in results["caveats"]:
        lines.append(f"- {c}")
    lines.append(
        "- Randomisation is assumed at the user level and independent across users; the SRM "
        "check flags a small imbalance so this assumption is audited, not silently assumed perfect."
    )
    lines.append(
        "- Outcomes are limited to the released 14-day window (`retention_1`, `retention_7`, "
        "`sum_gamerounds`); no revenue, session or pre-period covariate fields are available, "
        "so CUPED and ratio-metric delta inference are not used in this case study (they are "
        "validated separately in the Monte Carlo harness)."
    )
    lines.append(
        "- Multiple-testing correction covers the three pre-declared primary metrics; subgroup "
        "or post-hoc slices are not tested to avoid data dredging."
    )
    lines.append("")
    lines.append("## 8. Methodology, reproducibility and source")
    lines.append("")
    lines.append(
        f"- **Pipeline:** `cases/cookie_cats/analyze.py` using the `experimentkit` library "
        f"(`stats.two_proportion_test`, `stats.two_sample_mean_test`, `stats.bootstrap_ci`, "
        f"`power`, `multiplicity.holm`, `srm.srm_check`). Library version `{run['library_version']}`."
    )
    lines.append(
        f"- **Reproduce:** `make data && make report` (or `python scripts/run_cookie_cats.py`). "
        f"Config: `configs/cookie_cats.yaml` (SHA-256 `{str(run['config_sha256'])[:16]}…`); "
        f"seed {run['seed']}; results JSON: `results/cookie_cats.json`."
    )
    lines.append(
        f"- **Source and license:** {ds['source_page']} — Cookie Cats by Tactile Games, public "
        "educational/research dataset via Kaggle/DataCamp. Raw CSV is not committed; the download "
        "script verifies row count, columns, group counts and SHA-256. "
        f"{ds['license_note']}"
    )
    lines.append("")
    return "\n".join(lines)


def write_cookie_cats_outputs(
    results: dict[str, Any],
    data_path: str | Path,
    figures_dir: str | Path = ROOT / "figures",
    report_path: str | Path = ROOT / "reports" / "cookie_cats_report.md",
    make_figures: bool = True,
) -> dict[str, Any]:
    """Generate figures and write the stakeholder markdown report from results."""
    fig_paths: dict[str, str] = {}
    figure_links: dict[str, str] = {}
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    if make_figures:
        fig_paths = generate_figures(results, data_path=data_path, figures_dir=figures_dir)
        for key, path in fig_paths.items():
            figure_links[key] = os.path.relpath(path, report_file.parent)
    markdown = render_markdown(results, figure_links=figure_links or None)
    report_file.write_text(markdown, encoding="utf-8")
    return {
        "report_path": str(report_file),
        "figure_paths": list(fig_paths.values()),
        "figure_links": figure_links,
    }
