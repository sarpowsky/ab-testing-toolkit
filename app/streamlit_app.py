"""Interactive Streamlit app for experimentkit (7 tabs).

Run with ``make app`` or ``streamlit run app/streamlit_app.py``.  Every
statistical calculation is delegated to the ``experimentkit`` library or the
saved case-study pipeline outputs (no duplicated statistics logic).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats as sps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experimentkit import (  # noqa: E402
    apply_correction,
    bayes_binary,
    bayes_normal_from_summary,
    boundary_crossing_probability,
    cuped_test,
    min_detectable_effect_mean,
    min_detectable_effect_proportion,
    power_two_means,
    power_two_proportions,
    ratio_ab_test,
    ratio_ab_test_from_summary,
    sequential_boundaries,
    srm_check,
)

MC_JSON = ROOT / "results" / "mc_validation.json"
CC_JSON = ROOT / "results" / "cookie_cats.json"
CC_REPORT = ROOT / "reports" / "cookie_cats_report.md"
FIG_DIR = ROOT / "figures"

st.set_page_config(page_title="experimentkit — A/B Testing Toolkit", layout="wide")


def _plt_style() -> None:
    plt.rcParams.update(
        {"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25}
    )


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _show_fig(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Cached heavy helpers (primitive arguments only)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_boundaries(n_looks: int, alpha: float, spending: str) -> dict:
    b = sequential_boundaries(n_looks, alpha=alpha, spending=spending, grid_size=801)
    return b.to_dict()


@st.cache_data(show_spinner=False)
def cached_peek_rates(n_looks: int, alpha: float) -> dict:
    z_crit = float(sps.norm.ppf(1 - alpha / 2))
    always = boundary_crossing_probability(
        [z_crit] * n_looks, grid_size=801, limit=8.0
    )
    return {"always_peek_fp": float(always), "z_crit": z_crit}


@st.cache_data(show_spinner=False)
def cached_cuped_demo(n_per_arm: int, rho: float, tau: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm
    treatment = np.zeros(n, dtype=bool)
    treatment[n_per_arm:] = True
    x = rng.normal(0.0, 1.0, size=n)
    eps = rng.normal(0.0, 1.0, size=n)
    y = tau * treatment + rho * x + np.sqrt(max(1 - rho**2, 0.0)) * eps
    return {"treatment": treatment, "outcome": y, "covariate": x}


@st.cache_data(show_spinner=False)
def cached_ratio_demo(
    n_per_arm: int,
    baseline_ratio: float,
    lift_pct: float,
    lambda_x: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    x_t = 1.0 + rng.poisson(lambda_x, size=n_per_arm).astype(float)
    y_t = rng.poisson(baseline_ratio * (1 + lift_pct / 100) * x_t).astype(float)
    x_c = 1.0 + rng.poisson(lambda_x, size=n_per_arm).astype(float)
    y_c = rng.poisson(baseline_ratio * x_c).astype(float)
    return {"y_t": y_t, "x_t": x_t, "y_c": y_c, "x_c": x_c}


# ---------------------------------------------------------------------------
# Tab 1 — Power & sample size
# ---------------------------------------------------------------------------

def render_power_tab() -> None:
    st.subheader("Power & sample-size planning")
    st.caption(
        "Two-arm normal-approximation planning for binary and continuous metrics "
        "using `experimentkit.power` (allocation ratio = n_treatment / n_control)."
    )
    c1, c2 = st.columns([1.1, 1.0])
    with c1:
        metric = st.selectbox(
            "Metric type", ["Proportion (binary)", "Continuous (mean)"], key="pwr_metric"
        )
        alpha = st.slider("Alpha", 0.005, 0.20, 0.05, 0.005, key="pwr_alpha")
        target_power = st.slider("Target power", 0.50, 0.99, 0.80, 0.01, key="pwr_power")
        ratio = st.number_input(
            "Allocation ratio (n_treatment / n_control)", 0.25, 4.0, 1.0, 0.25, key="pwr_ratio"
        )
        alternative = st.selectbox(
            "Alternative", ["two-sided", "greater", "less"], key="pwr_alt"
        )
    res = None
    curve_target_powers = np.round(np.linspace(0.5, 0.95, 10), 2)
    with c2:
        if metric.startswith("Proportion"):
            p1 = st.number_input(
                "Baseline rate p1 (control)", 0.005, 0.995, 0.10, 0.005, format="%.3f",
                key="pwr_p1",
            )
            mode = st.radio(
                "Specify effect as",
                ["Relative MDE (%)", "Absolute MDE (pp)", "Treatment rate p2"],
                horizontal=True,
                key="pwr_mode",
            )
            direction = -1.0 if alternative == "less" else 1.0
            if mode == "Relative MDE (%)":
                rel_pct = st.number_input("Relative MDE (%)", 0.1, 200.0, 20.0, 0.5, key="pwr_rel")
                p2 = p1 * (1 + direction * rel_pct / 100.0)
                kwargs = {"p2": p2}
            elif mode == "Absolute MDE (pp)":
                abs_pp = st.number_input("Absolute MDE (pp)", 0.01, 50.0, 1.0, 0.05, key="pwr_abs")
                p2 = p1 + direction * abs_pp / 100.0
                kwargs = {"p2": p2}
            else:
                p2 = st.number_input("Treatment rate p2", 0.005, 0.995, 0.12, 0.005, format="%.3f", key="pwr_p2")
                kwargs = {"p2": p2}
            try:
                res = power_two_proportions(
                    p1=p1, alpha=alpha, power=target_power, ratio=ratio,
                    alternative=alternative, **kwargs
                )
                curve = [
                    (
                        float(tp),
                        power_two_proportions(
                            p1=p1, alpha=alpha, power=float(tp), ratio=ratio,
                            alternative=alternative, **kwargs
                        ).n_total,
                    )
                    for tp in curve_target_powers
                    if float(tp) <= target_power + 1e-9
                ]
            except ValueError as exc:
                st.error(f"Invalid planning inputs: {exc}")
        else:
            delta = st.number_input(
                "Effect size δ = μ_t − μ_c (signed)", -1000.0, 1000.0, 0.20, 0.05,
                help="Use a negative δ for alternative='less'.", key="pwr_delta",
            )
            sigma = st.number_input("Within-arm SD σ", 0.01, 1000.0, 1.0, 0.1, key="pwr_sigma")
            try:
                res = power_two_means(
                    delta=delta, sigma=sigma, alpha=alpha, power=target_power,
                    ratio=ratio, alternative=alternative
                )
                curve = [
                    (
                        float(tp),
                        power_two_means(
                            delta=delta, sigma=sigma, alpha=alpha, power=float(tp),
                            ratio=ratio, alternative=alternative
                        ).n_total,
                    )
                    for tp in curve_target_powers
                    if float(tp) <= target_power + 1e-9
                ]
            except ValueError as exc:
                st.error(f"Invalid planning inputs: {exc}")

    if res is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Control-arm n per arm", f"{res.n_per_arm:,}")
        m2.metric("Treatment-arm n", f"{res.n_treatment:,}")
        m3.metric("Total n", f"{res.n_total:,}")
        m4.metric("Achieved power", f"{res.achieved_power:.3f}")
        st.caption(
            f"Baseline = {res.baseline:.4g}; alternative value = {res.alternative_value:.4g}; "
            f"MDE = {res.mde:.4g}"
            + (f" (relative {res.mde_relative*100:.2f}%)" if res.mde_relative is not None else "")
            + f"; target power = {res.target_power:.2f}; ratio = {res.ratio:g}."
        )
        if metric.startswith("Proportion"):
            try:
                mde_obs = min_detectable_effect_proportion(
                    p1=res.baseline, n_per_arm=res.n_per_arm, alpha=alpha,
                    power=target_power, ratio=ratio, alternative=alternative,
                )
                st.info(
                    f"At n_per_arm={res.n_per_arm:,}, the 80%-power MDE is "
                    f"{mde_obs.mde*100:.3f} pp ({mde_obs.mde_relative*100:.2f}% relative)."
                )
            except ValueError:
                pass
        else:
            mde_obs = min_detectable_effect_mean(
                sigma=float(sigma), n_per_arm=res.n_per_arm, alpha=alpha,
                power=target_power, ratio=ratio, alternative=alternative,
            )
            st.info(
                f"At n_per_arm={res.n_per_arm:,}, the {target_power:.0%}-power MDE is "
                f"{mde_obs.mde:.4g} (δ/σ = {mde_obs.mde/float(sigma):.3f})."
            )
        if len(curve) >= 2:
            _plt_style()
            fig, ax = plt.subplots(figsize=(7.5, 3.4))
            xs = [c[0] for c in curve]
            ys = [c[1] for c in curve]
            ax.plot(xs, ys, marker="o", color="#4C72B0")
            ax.axvline(target_power, color="#DD8452", ls="--", label=f"Selected power {target_power:.2f}")
            ax.set_xlabel("Target power")
            ax.set_ylabel("Total sample size n")
            ax.set_title("Required total sample size vs target power")
            ax.legend(frameon=False)
            _show_fig(fig)


# ---------------------------------------------------------------------------
# Tab 2 — Sequential / peeking demo
# ---------------------------------------------------------------------------

def render_sequential_tab() -> None:
    st.subheader("Sequential monitoring & alpha spending")
    mc = _load_json(MC_JSON)
    if mc and "sequential_peeking" in mc:
        seq = mc["sequential_peeking"]
        st.markdown("**Saved full-run simulation result** (`results/mc_validation.json`):")
        a, b, c, d = st.columns(4)
        a.metric("Always-peek FP (target ~18%)", f"{seq['always_peek_fp']*100:.2f}% ± {seq['always_peek_fp_se']*100:.2f}%")
        b.metric("OBF FWER (nominal 5%)", f"{seq['obf_fwer']*100:.2f}% ± {seq['obf_fwer_se']*100:.2f}%")
        c.metric("Fixed-horizon power", f"{seq['fixed_power_nominal']*100:.1f}%")
        d.metric("OBF power / cost", f"{seq['sequential_power']*100:.2f}% / {seq['power_cost_pp']:.2f} pp")
        st.caption(
            f"K={seq['looks']} equally spaced looks, two-sided α={seq['alpha']}, "
            f"{seq['reps']:,} Brownian paths, drift={seq['drift']:.3f}; analytic "
            f"always-peek FP at K={seq['looks']} = {seq['always_peek_analytic']*100:.2f}%."
        )
    else:
        st.info("Run `make validate` to populate saved Monte Carlo results.")

    st.divider()
    c1, c2, c3 = st.columns(3)
    k = c1.slider("Number of looks K", 2, 20, 14, key="seq_k")
    alpha = c2.selectbox("Two-sided alpha", [0.01, 0.05, 0.10], index=1, key="seq_alpha")
    spending = c3.selectbox("Spending function", ["obf", "pocock"], key="seq_spending")
    bounds = cached_boundaries(int(k), float(alpha), str(spending))
    rates = cached_peek_rates(int(k), float(alpha))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Naive always-peek FP (analytic)", f"{rates['always_peek_fp']*100:.2f}%")
    m2.metric("OBF/Pocock calibrated FWER", f"{bounds['crossing_probability'][-1]*100:.2f}%")
    m3.metric("First-look boundary z", f"{bounds['boundary_z'][0]:.2f}")
    m4.metric("Final-look boundary z", f"{bounds['boundary_z'][-1]:.2f}")
    st.info(
        f"Nominal two-sided α = {alpha:.0%} at the final look. With K={k} equally spaced looks, "
        f"re-testing at nominal α every look inflates the false-positive rate to "
        f"{rates['always_peek_fp']*100:.1f}%; {spending.upper()} alpha spending controls the "
        "family-wise error while preserving most fixed-horizon power."
    )
    df = pd.DataFrame(
        {
            "look": np.arange(1, int(k) + 1),
            "information_fraction": bounds["information_fractions"],
            "cumulative_alpha_spent": bounds["cumulative_alpha_spent"],
            "alpha_increment": bounds["alpha_increment"],
            "boundary_z": bounds["boundary_z"],
            "boundary_p": bounds["boundary_p"],
        }
    )
    left, right = st.columns([1.15, 1.0])
    with left:
        _plt_style()
        fig, ax = plt.subplots(figsize=(7.0, 3.4))
        ax.plot(df["look"], df["boundary_z"], marker="o", color="#1f77b4", label=f"{spending.upper()} boundary z")
        ax.axhline(rates["z_crit"], color="#d62728", ls="--", label="Fixed-horizon z (naive)")
        ax.set_xlabel("Look number")
        ax.set_ylabel("Two-sided z boundary")
        ax.set_title(f"Group-sequential boundaries (K={k}, α={alpha})")
        ax.legend(frameon=False, fontsize=8)
        _show_fig(fig)
    with right:
        st.dataframe(df, hide_index=True, width="stretch", height=320)
    st.caption(
        "Interim analysis helper: `analyze_interim(z_stat, look_index, boundaries=...)` rejects "
        "when |z| ≥ boundary_z (equivalently nominal two-sided p ≤ boundary_p)."
    )


# ---------------------------------------------------------------------------
# Tab 3 — CUPED
# ---------------------------------------------------------------------------

def render_cuped_tab() -> None:
    st.subheader("CUPED variance reduction")
    st.caption(
        "CUPED adjusts outcomes by Y_adj = Y − θ(X − X̄), θ = Cov(X,Y)/Var(X); "
        "variance reduction ≈ ρ² (residual variance ratio ≈ 1 − ρ²)."
    )
    mode = st.radio(
        "Data source", ["Synthetic demo", "Upload CSV"], horizontal=True, key="cuped_mode"
    )
    treatment = outcome = covariate = None
    if mode == "Synthetic demo":
        c1, c2, c3, c4 = st.columns(4)
        n_arm = c1.slider("Users per arm", 50, 2000, 400, 50, key="cuped_n")
        rho = c2.slider("Covariate correlation ρ", 0.0, 0.95, 0.60, 0.05, key="cuped_rho")
        tau = c3.slider("True treatment effect τ", -1.0, 1.0, 0.20, 0.05, key="cuped_tau")
        seed = int(c4.number_input("Seed", 0, 9999, 42, key="cuped_seed"))
        demo = cached_cuped_demo(int(n_arm), float(rho), float(tau), seed)
        treatment, outcome, covariate = demo["treatment"], demo["outcome"], demo["covariate"]
        theta_source = st.selectbox("Theta estimated from", ["pooled", "control"], key="cuped_theta_source")
        cov_mean = None
    else:
        up = st.file_uploader("Upload CSV with treatment (0/1), outcome, covariate", type=["csv"], key="cuped_file")
        if up is not None:
            df = pd.read_csv(up)
            st.dataframe(df.head(), hide_index=True)
            cols = list(df.columns)
            c1, c2, c3 = st.columns(3)
            t_col = c1.selectbox("Treatment column (0/1 or bool)", cols, key="cuped_tcol")
            y_col = c2.selectbox("Outcome column", cols, index=min(1, len(cols) - 1), key="cuped_ycol")
            x_col = c3.selectbox("Covariate column", cols, index=min(2, len(cols) - 1), key="cuped_xcol")
            treatment = df[t_col].to_numpy()
            outcome = df[y_col].to_numpy()
            covariate = df[x_col].to_numpy()
            theta_source = "pooled"
            cov_mean = None
        else:
            st.info("Upload a CSV or switch to the synthetic demo.")
            return
    try:
        res = cuped_test(
            treatment, outcome, covariate, alpha=0.05,
            theta_source=theta_source, covariate_mean=cov_mean,
        )
    except ValueError as exc:
        st.error(f"CUPED error: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("θ (CUPED coefficient)", f"{res.theta:.4f}")
    m2.metric("Variance reduction", f"{res.variance_reduction_pct:.2f}%")
    m3.metric("Corr(X,Y)² (theoretical ≈ρ²)", f"{res.theoretical_variance_reduction_pct:.2f}%")
    m4.metric("Adjusted effect", f"{res.adjusted_effect:+.4f}")
    table = pd.DataFrame(
        [
            {
                "analysis": "Raw outcome",
                "effect": res.raw_effect,
                "se": res.raw_se,
                "ci_lower": res.raw_ci_lower,
                "ci_upper": res.raw_ci_upper,
                "p_value": res.raw_p_value,
            },
            {
                "analysis": "CUPED adjusted",
                "effect": res.adjusted_effect,
                "se": res.adjusted_se,
                "ci_lower": res.adjusted_ci_lower,
                "ci_upper": res.adjusted_ci_upper,
                "p_value": res.adjusted_p_value,
            },
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")
    _plt_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ypos = np.arange(2)
    ax.errorbar(
        table["effect"], ypos,
        xerr=[table["effect"] - table["ci_lower"], table["ci_upper"] - table["effect"]],
        fmt="o", capsize=6, lw=1.8, color="#1f77b4",
    )
    ax.axvline(0.0, color="black", ls="--", lw=1)
    ax.set_yticks(ypos, table["analysis"])
    ax.set_xlabel("Treatment − control effect with 95% CI")
    ax.set_title(
        f"CUPED: variance reduction {res.variance_reduction_pct:.1f}% "
        f"(θ̂={res.theta:.3f}, n_t={res.n_treatment:,}, n_c={res.n_control:,})"
    )
    _show_fig(fig)


# ---------------------------------------------------------------------------
# Tab 4 — Ratio metric delta method
# ---------------------------------------------------------------------------

def render_ratio_tab() -> None:
    st.subheader("Ratio metrics — delta method")
    st.caption(
        "Ratio R = ΣY/ΣX (e.g. clicks/sessions); Var(R̂) via delta method with per-user "
        "covariance: Var(R̂) ≈ (s_y² + R̂² s_x² − 2 R̂ s_xy) / (n x̄²)."
    )
    mode = st.radio(
        "Input mode", ["Demo data", "Upload CSV", "Summary statistics"], horizontal=True,
        key="ratio_mode",
    )
    res = None
    try:
        if mode == "Demo data":
            c1, c2, c3, c4, c5 = st.columns(5)
            n_arm = c1.slider("Users per arm", 100, 5000, 1000, 100, key="ratio_n")
            base = c2.number_input("Baseline ratio", 0.05, 5.0, 0.50, 0.05, key="ratio_base")
            lift_pct = c3.slider("Treatment lift (%)", -30.0, 30.0, 10.0, 1.0, key="ratio_lift")
            lam_x = c4.slider("Mean sessions λ", 1.0, 8.0, 3.0, 0.5, key="ratio_lam")
            seed = int(c5.number_input("Seed", 0, 9999, 42, key="ratio_seed"))
            d = cached_ratio_demo(int(n_arm), float(base), float(lift_pct), float(lam_x), seed)
            res = ratio_ab_test(d["y_t"], d["x_t"], d["y_c"], d["x_c"], alpha=0.05)
        elif mode == "Upload CSV":
            st.caption("CSV needs columns: y (numerator), x (denominator), treatment (0/1).")
            up = st.file_uploader("Upload ratio-metric CSV", type=["csv"], key="ratio_file")
            if up is None:
                st.info("Upload a CSV to compute the delta-method comparison.")
                return
            df = pd.read_csv(up)
            st.dataframe(df.head(), hide_index=True)
            cols = list(df.columns)
            c1, c2, c3 = st.columns(3)
            y_col = c1.selectbox("Numerator y", cols, index=0, key="ratio_ycol")
            x_col = c2.selectbox("Denominator x", cols, index=min(1, len(cols) - 1), key="ratio_xcol")
            t_col = c3.selectbox("Treatment (0/1/bool)", cols, index=min(2, len(cols) - 1), key="ratio_tcol")
            tr = df[t_col]
            tr_bool = tr.astype(bool) if tr.dtype == bool else tr.astype(float) == 1.0
            res = ratio_ab_test(
                df.loc[tr_bool, y_col].to_numpy(),
                df.loc[tr_bool, x_col].to_numpy(),
                df.loc[~tr_bool, y_col].to_numpy(),
                df.loc[~tr_bool, x_col].to_numpy(),
                alpha=0.05,
            )
        else:
            st.caption("Paste arm-level means, sample variances/covariances (ddof=1) and n.")
            c_t, c_c = st.columns(2)
            with c_t:
                st.markdown("**Treatment arm**")
                n_t = st.number_input("n", 2, 10_000_000, 1000, key="ratio_s_nt")
                mx_t = st.number_input("mean_x", 0.001, 1e6, 4.0, 0.1, key="ratio_s_mxt")
                my_t = st.number_input("mean_y", 0.0, 1e6, 2.1, 0.1, key="ratio_s_myt")
                vx_t = st.number_input("var_x", 0.0, 1e6, 3.0, 0.1, key="ratio_s_vxt")
                vy_t = st.number_input("var_y", 0.0, 1e6, 2.5, 0.1, key="ratio_s_vyt")
                cxy_t = st.number_input("cov_xy", -1e6, 1e6, 1.5, 0.1, key="ratio_s_cxyt")
            with c_c:
                st.markdown("**Control arm**")
                n_c = st.number_input("n", 2, 10_000_000, 1000, key="ratio_s_nc")
                mx_c = st.number_input("mean_x", 0.001, 1e6, 4.0, 0.1, key="ratio_s_mxc")
                my_c = st.number_input("mean_y", 0.0, 1e6, 2.0, 0.1, key="ratio_s_myc")
                vx_c = st.number_input("var_x", 0.0, 1e6, 3.0, 0.1, key="ratio_s_vxc")
                vy_c = st.number_input("var_y", 0.0, 1e6, 2.5, 0.1, key="ratio_s_vyc")
                cxy_c = st.number_input("cov_xy", -1e6, 1e6, 1.5, 0.1, key="ratio_s_cxyc")
            res = ratio_ab_test_from_summary(
                int(n_t), float(mx_t), float(my_t), float(vx_t), float(vy_t), float(cxy_t),
                int(n_c), float(mx_c), float(my_c), float(vx_c), float(vy_c), float(cxy_c),
                alpha=0.05,
            )
    except ValueError as exc:
        st.error(f"Ratio analysis error: {exc}")
        return

    if res is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Treatment ratio", f"{res.estimate_treatment:.4f}")
        m2.metric("Control ratio", f"{res.estimate_control:.4f}")
        m3.metric("Difference (T − C)", f"{res.diff:+.4f}")
        m4.metric("p-value", f"{res.p_value:.4f}")
        st.write(
            f"SE(diff) = {res.se:.4f}; 95% CI [{res.ci_lower:+.4f}, {res.ci_upper:+.4f}]; "
            f"z = {res.z_stat:.2f}; relative lift = {res.relative_lift*100:+.2f}% "
            f"(95% CI [{res.relative_lift_ci_lower*100:+.2f}%, {res.relative_lift_ci_upper*100:+.2f}%])."
        )
        _plt_style()
        fig, ax = plt.subplots(figsize=(6.8, 3.2))
        arms = ["Control", "Treatment"]
        ests = [res.estimate_control, res.estimate_treatment]
        ses = [res.se_control, res.se_treatment]
        ax.bar(arms, ests, yerr=[1.96 * s for s in ses], capsize=6, color=["#4C72B0", "#DD8452"])
        ax.set_ylabel("Ratio estimate with 95% CI")
        ax.set_title(f"Delta-method ratio estimates (z={res.z_stat:.2f}, p={res.p_value:.4f})")
        _show_fig(fig)
        st.caption(
            f"Linearised SE (per-unit z_i = (Y_i − R̂ X_i)/x̄): "
            f"treatment {res.treatment.linearized_se:.4f}, control {res.control.linearized_se:.4f}. "
            "Warning: " + str(res.treatment.warning or res.control.warning or "none") + "."
        )


# ---------------------------------------------------------------------------
# Tab 5 — Bayesian readouts
# ---------------------------------------------------------------------------

def render_bayesian_tab() -> None:
    st.subheader("Bayesian readouts")
    metric = st.radio("Metric type", ["Binary (Beta–Binomial)", "Continuous (Normal–Normal)"], horizontal=True, key="bayes_metric")
    if metric.startswith("Binary"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Treatment**")
            s_t = st.number_input("Successes", 0, 10_000_000, 120, key="bayes_st")
            n_t = st.number_input("Trials ", 1, 10_000_000, 1000, key="bayes_nt")
        with c2:
            st.markdown("**Control**")
            s_c = st.number_input("Successes ", 0, 10_000_000, 100, key="bayes_sc")
            n_c = st.number_input("Trials  ", 1, 10_000_000, 1000, key="bayes_nc")
        c3, c4, c5 = st.columns(3)
        prior_label = c3.selectbox("Beta prior", ["Uniform Beta(1, 1)", "Jeffreys Beta(0.5, 0.5)"], key="bayes_prior")
        prior_a, prior_b = (1.0, 1.0) if prior_label.startswith("Uniform") else (0.5, 0.5)
        alpha = c4.selectbox("CrI level alpha", [0.05, 0.10], key="bayes_alpha_b")
        n_draws = int(c5.select_slider("Posterior draws", [20_000, 50_000, 100_000, 200_000], value=50_000, key="bayes_draws_b"))
        try:
            res = bayes_binary(
                int(s_t), int(n_t), int(s_c), int(n_c), prior_a=prior_a, prior_b=prior_b,
                alpha=float(alpha), n_draws=n_draws, seed=42,
            )
        except ValueError as exc:
            st.error(f"Bayesian error: {exc}")
            return
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(p_treat > p_control)", f"{res.probability_treat_better:.4f}")
        m2.metric("Expected loss if ship treatment", f"{res.expected_loss_treatment:.5f}")
        m3.metric("Expected loss if keep control", f"{res.expected_loss_control:.5f}")
        m4.metric("Recommendation", res.recommendation.replace("_", " "))
        st.write(
            f"Posterior means: treatment {res.posterior_mean_treatment:.4f} "
            f"(Beta({res.posterior_a_treatment:.1f}, {res.posterior_b_treatment:.1f})), "
            f"control {res.posterior_mean_control:.4f} "
            f"(Beta({res.posterior_a_control:.1f}, {res.posterior_b_control:.1f}))."
        )
        st.write(
            f"Absolute difference CrI: [{res.diff_ci_lower:+.5f}, {res.diff_ci_upper:+.5f}]; "
            f"relative lift mean {res.relative_lift_mean*100:+.2f}% "
            f"(CrI [{res.relative_lift_ci_lower*100:+.2f}%, {res.relative_lift_ci_upper*100:+.2f}%])."
        )
        _plt_style()
        fig, ax = plt.subplots(figsize=(7.0, 3.3))
        xs = np.linspace(0, 1, 500)
        at, bt = res.posterior_a_treatment, res.posterior_b_treatment
        ac, bc = res.posterior_a_control, res.posterior_b_control
        lo = max(
            0.0,
            min(
                res.posterior_mean_treatment - 4 * res.posterior_sd_treatment,
                res.posterior_mean_control - 4 * res.posterior_sd_control,
            ),
        )
        hi = min(
            1.0,
            max(
                res.posterior_mean_treatment + 4 * res.posterior_sd_treatment,
                res.posterior_mean_control + 4 * res.posterior_sd_control,
            ),
        )
        mask = (xs >= lo) & (xs <= hi)
        ax.plot(xs[mask], sps.beta.pdf(xs[mask], at, bt), color="#DD8452", lw=2, label="Treatment posterior")
        ax.plot(xs[mask], sps.beta.pdf(xs[mask], ac, bc), color="#4C72B0", lw=2, label="Control posterior")
        ax.axvline(res.posterior_mean_treatment, color="#DD8452", ls=":")
        ax.axvline(res.posterior_mean_control, color="#4C72B0", ls=":")
        ax.set_xlabel("Conversion rate")
        ax.set_ylabel("Posterior density")
        ax.set_title(f"Posterior distributions — P(B > A) = {res.probability_treat_better:.3f}")
        ax.legend(frameon=False, fontsize=8)
        _show_fig(fig)
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Treatment**")
            mean_t = st.number_input("Mean", -1e6, 1e6, 1.20, 0.05, key="bayes_mt")
            sd_t = st.number_input("SD", 0.0, 1e6, 1.00, 0.05, key="bayes_sdt")
            n_t = st.number_input("Sample size ", 2, 10_000_000, 400, key="bayes_ntc")
        with c2:
            st.markdown("**Control**")
            mean_c = st.number_input("Mean ", -1e6, 1e6, 1.00, 0.05, key="bayes_mc")
            sd_c = st.number_input("SD  ", 0.0, 1e6, 1.00, 0.05, key="bayes_sdc")
            n_c = st.number_input("Sample size  ", 2, 10_000_000, 400, key="bayes_ncc")
        c3, c4, c5 = st.columns(3)
        prior_label = c3.selectbox("Prior on arm means", ["Flat (weakly informative/none)", "Normal prior"], key="bayes_prior_n")
        prior_mu = prior_sd = None
        if prior_label == "Normal prior":
            prior_mu = c4.number_input("Prior mean", -1e6, 1e6, 0.0, 0.1, key="bayes_pmu")
            prior_sd = c4.number_input("Prior SD", 0.001, 1e6, 10.0, 0.1, key="bayes_psd")
        alpha = c5.selectbox("CrI level alpha", [0.05, 0.10], key="bayes_alpha_n")
        try:
            res = bayes_normal_from_summary(
                float(mean_t), float(sd_t), int(n_t), float(mean_c), float(sd_c), int(n_c),
                prior_mu=float(prior_mu) if prior_mu is not None else 0.0,
                prior_sd=float(prior_sd) if prior_sd is not None else None,
                alpha=float(alpha), n_draws=50_000, seed=42,
            )
        except ValueError as exc:
            st.error(f"Bayesian error: {exc}")
            return
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P(μ_treat > μ_control)", f"{res.probability_treat_better:.4f}")
        m2.metric("Expected loss if ship treatment", f"{res.expected_loss_treatment:.4f}")
        m3.metric("Expected loss if keep control", f"{res.expected_loss_control:.4f}")
        m4.metric("Recommendation", res.recommendation.replace("_", " "))
        st.write(
            f"Posterior diff mean = {res.diff_mean:+.4f}, SD = {res.diff_sd:.4f}; "
            f"CrI [{res.ci_lower:+.4f}, {res.ci_upper:+.4f}]; relative lift mean "
            f"{res.relative_lift_mean*100:+.2f}% (CrI [{res.relative_lift_ci_lower*100:+.2f}%, "
            f"{res.relative_lift_ci_upper*100:+.2f}%])."
        )
        _plt_style()
        fig, ax = plt.subplots(figsize=(7.0, 3.3))
        lo = min(res.posterior_mean_treatment - 4 * res.posterior_sd_treatment,
                 res.posterior_mean_control - 4 * res.posterior_sd_control)
        hi = max(res.posterior_mean_treatment + 4 * res.posterior_sd_treatment,
                 res.posterior_mean_control + 4 * res.posterior_sd_control)
        xs = np.linspace(lo, hi, 500)
        if res.posterior_sd_treatment > 0:
            ax.plot(xs, sps.norm.pdf(xs, res.posterior_mean_treatment, res.posterior_sd_treatment),
                    color="#DD8452", lw=2, label="Treatment posterior mean")
        else:
            ax.axvline(res.posterior_mean_treatment, color="#DD8452", label="Treatment posterior mean")
        if res.posterior_sd_control > 0:
            ax.plot(xs, sps.norm.pdf(xs, res.posterior_mean_control, res.posterior_sd_control),
                    color="#4C72B0", lw=2, label="Control posterior mean")
        else:
            ax.axvline(res.posterior_mean_control, color="#4C72B0", label="Control posterior mean")
        ax.set_xlabel("Arm mean")
        ax.set_ylabel("Posterior density")
        ax.set_title(f"Posterior distributions — P(B > A) = {res.probability_treat_better:.3f}")
        ax.legend(frameon=False, fontsize=8)
        _show_fig(fig)
    st.caption(
        "Expected loss = E[max(control − treatment, 0)] when shipping treatment (and the "
        "reverse when keeping control); it is in probability units for binary metrics and "
        "metric units for continuous metrics. Lower loss favours that action."
    )


# ---------------------------------------------------------------------------
# Tab 6 — Multiplicity & SRM
# ---------------------------------------------------------------------------

def _parse_p_values(text: str) -> list[float]:
    tokens = [t for t in text.replace("\n", ",").replace(";", ",").split(",") if t.strip()]
    return [float(t) for t in tokens]


def _parse_counts(text: str) -> tuple[list[str], list[int]]:
    labels: list[str] = []
    counts: list[int] = []
    for line in text.replace(";", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            lab, val = line.split(":", 1)
            labels.append(lab.strip())
            counts.append(int(float(val.strip())))
        else:
            for token in line.split(","):
                token = token.strip()
                if not token:
                    continue
                labels.append(f"arm_{len(counts)}")
                counts.append(int(float(token)))
    return labels, counts


def render_multiplicity_tab() -> None:
    st.subheader("Multiple-testing correction & SRM check")
    left, right = st.columns(2)

    with left:
        st.markdown("#### Multiple-testing correction")
        p_text = st.text_area(
            "P-values (comma or newline separated)",
            value="0.0012, 0.021, 0.038, 0.20",
            height=80,
            key="mult_p",
        )
        c1, c2 = st.columns(2)
        alpha = c1.selectbox("Alpha", [0.01, 0.05, 0.10], index=1, key="mult_alpha")
        method = c2.selectbox(
            "Correction method",
            ["holm", "bonferroni", "benjamini-hochberg"],
            key="mult_method",
        )
        try:
            pvals = _parse_p_values(p_text)
            if not pvals:
                st.info("Enter at least one p-value.")
            else:
                res = apply_correction(pvals, method=method, alpha=float(alpha))
                df = pd.DataFrame(
                    {
                        "test": res.labels,
                        "p_raw": res.p_values,
                        "p_adjusted": res.adjusted_p_values,
                        "reject_raw": res.raw_reject,
                        "reject_adjusted": res.reject,
                    }
                )
                st.dataframe(df, hide_index=True, width="stretch")
                st.caption(
                    f"Method: {res.method}; family size m={res.n_tests}; alpha={res.alpha}. "
                    f"Rejected after correction: {sum(res.reject)} / {res.n_tests}."
                )
        except ValueError as exc:
            st.error(f"Multiplicity error: {exc}")

    with right:
        st.markdown("#### Sample Ratio Mismatch (SRM)")
        counts_text = st.text_area(
            "Arm counts (one per line as `label: count` or plain counts)",
            value="gate_30: 44700\ngate_40: 45489",
            height=80,
            key="srm_counts",
        )
        c1, c2 = st.columns(2)
        ratios_text = c1.text_input("Expected ratios (comma separated)", value="1, 1", key="srm_ratios")
        alpha_s = c2.selectbox("SRM alpha", [0.01, 0.05, 0.10], index=1, key="srm_alpha")
        try:
            labels, counts = _parse_counts(counts_text)
            if len(counts) < 2:
                st.info("Enter at least two arm counts.")
            else:
                ratios = [float(x) for x in ratios_text.split(",") if x.strip()]
                res = srm_check(counts, expected_ratios=ratios or None, alpha=float(alpha_s), labels=labels)
                m1, m2, m3 = st.columns(3)
                m1.metric("Chi-square", f"{res.chi2_stat:.3f} (df={res.dof})")
                m2.metric("p-value", f"{res.p_value:.5f}")
                m3.metric("SRM detected", "YES" if res.srm_detected else "no")
                df = pd.DataFrame(
                    {
                        "arm": res.labels,
                        "observed": res.observed,
                        "expected": res.expected_counts,
                        "observed_share": res.observed_proportions,
                        "relative_diff": res.relative_differences,
                    }
                )
                st.dataframe(df, hide_index=True, width="stretch")
                if res.warning:
                    st.warning(res.warning)
                _plt_style()
                fig, ax = plt.subplots(figsize=(6.2, 3.0))
                x = np.arange(len(res.labels))
                ax.bar(x - 0.18, res.observed, width=0.36, color="#4C72B0", label="Observed")
                ax.bar(x + 0.18, res.expected_counts, width=0.36, color="#B0B0B0", label="Expected")
                ax.set_xticks(x, res.labels)
                ax.set_ylabel("Users")
                ax.set_title(f"SRM check: χ²={res.chi2_stat:.2f}, p={res.p_value:.4f}")
                ax.legend(frameon=False, fontsize=8)
                _show_fig(fig)
        except (ValueError, TypeError) as exc:
            st.error(f"SRM error: {exc}")


# ---------------------------------------------------------------------------
# Tab 7 — Cookie Cats case study
# ---------------------------------------------------------------------------

def render_cookie_cats_tab() -> None:
    st.subheader("Cookie Cats case study (90,189 users)")
    if st.button("Re-run Cookie Cats analysis from raw CSV (~5s)", key="cc_rerun"):
        with st.spinner("Running pipeline..."):
            try:
                from cases.cookie_cats import analyze as cc_analyze
                from cases.cookie_cats import report as cc_report

                res = cc_analyze.run_analysis()
                cc_report.write_cookie_cats_outputs(res, data_path=ROOT / "data" / "cookie_cats.csv")
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not rerun pipeline: {exc}")
    data = _load_json(CC_JSON)
    if data is None:
        st.warning("No saved Cookie Cats results found. Run `make report` to generate them.")
        return
    ds = data["dataset"]
    srm_b = data["srm"]
    metrics = data["metrics"]
    r7 = metrics["retention_7"]
    r1 = metrics["retention_1"]
    st.success(
        f"Saved pipeline output: {ds['rows']:,} users "
        f"({ds['groups']}), generated {data['run']['timestamp']}."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recommended arm", data["decision"]["recommended_arm"])
    m2.metric("7-day retention diff", f"{r7['diff_pp']:+.2f} pp (Holm p={r7['p_holm']:.4f})")
    m3.metric("1-day retention diff", f"{r1['diff_pp']:+.2f} pp (Holm p={r1['p_holm']:.4f})")
    m4.metric("SRM p-value", f"{srm_b['p_value']:.4f} ({'flagged' if srm_b['srm_detected'] else 'ok'})")
    st.markdown(f"**Recommendation:** {data['recommendation']}")
    st.markdown("**Results table**")
    rows = []
    for name in data["multiplicity"]["family"]:
        m = metrics[name]
        if m["type"] == "binary":
            ctrl, trt = m["rate_control"], m["rate_treatment"]
            diff_s = f"{m['diff_pp']:+.3f} pp"
        else:
            ctrl, trt = m["mean_control"], m["mean_treatment"]
            diff_s = f"{m['diff']:+.3f}"
        rows.append(
            {
                "metric": name,
                "control": ctrl,
                "treatment": trt,
                "abs_diff": diff_s,
                "p_raw": m["p_raw"],
                "p_holm": m["p_holm"],
                "reject_holm": m["reject_holm"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(
        f"**SRM:** χ²={srm_b['chi2_stat']:.3f}, p={srm_b['p_value']:.5f}; observed counts "
        f"{', '.join(f'{k}: {v:,}' for k, v in srm_b.get('observed', {}).items()) if isinstance(srm_b.get('observed'), dict) else srm_b['observed']}"
        f" (max arm-share deviation {srm_b['max_arm_share_deviation_pp']:.3f} pp)."
    )
    st.markdown("**Sensitivity — excluding the extreme `sum_gamerounds` outlier**")
    sens = data["sensitivity"]["outlier_exclusion"]
    st.write(
        f"Rule: `{sens['outlier_detection']['rule']}` flags "
        f"{sens['outlier_detection']['n_flagged']} user(s). "
        f"Mean difference without outlier: {sens['metric_without_outlier']['diff']:+.3f} rounds "
        f"(95% CI [{sens['metric_without_outlier']['ci'][0]:+.2f}, "
        f"{sens['metric_without_outlier']['ci'][1]:+.2f}], p={sens['metric_without_outlier']['p_raw']:.4f})."
    )
    st.markdown("**Figures**")
    fig_files = [
        ("Retention rates with 95% Wilson CIs", "cookie_cats_retention_ci.png"),
        ("sum_gamerounds distribution (log scale)", "cookie_cats_gamerounds_dist.png"),
        ("SRM check", "cookie_cats_srm.png"),
        ("Power / MDE context", "cookie_cats_power.png"),
    ]
    cols = st.columns(2)
    for i, (caption, fname) in enumerate(fig_files):
        fpath = FIG_DIR / fname
        if fpath.exists():
            with cols[i % 2]:
                st.image(str(fpath), caption=caption, width="stretch")
    if CC_REPORT.exists():
        st.caption("Full stakeholder readout: `reports/cookie_cats_report.md`")
        with st.expander("Preview stakeholder report markdown"):
            st.markdown(CC_REPORT.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("experimentkit — A/B Testing & Experimentation Toolkit")
    st.caption(
        "Power planning · sequential monitoring with alpha spending · CUPED · ratio delta method · "
        "Bayesian readouts · multiplicity correction & SRM checks · Cookie Cats case study"
    )
    tabs = st.tabs(
        [
            "1. Power & sample size",
            "2. Sequential / peeking",
            "3. CUPED",
            "4. Ratio delta method",
            "5. Bayesian",
            "6. Multiplicity & SRM",
            "7. Cookie Cats case study",
        ]
    )
    with tabs[0]:
        render_power_tab()
    with tabs[1]:
        render_sequential_tab()
    with tabs[2]:
        render_cuped_tab()
    with tabs[3]:
        render_ratio_tab()
    with tabs[4]:
        render_bayesian_tab()
    with tabs[5]:
        render_multiplicity_tab()
    with tabs[6]:
        render_cookie_cats_tab()


if __name__ == "__main__":
    main()
