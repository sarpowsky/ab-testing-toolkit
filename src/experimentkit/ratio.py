"""Delta-method inference for ratio metrics (e.g. clicks/sessions, revenue/user).

Ratio metric
------------
For unit (e.g. user) ``i`` in an arm, let ``Y_i`` be the numerator and ``X_i``
the denominator (``X_i >= 0``, ``E[X] > 0``).  The metric is the ratio of
totals:

.. math:: R = \\frac{\\sum_i Y_i}{\\sum_i X_i} = \\frac{\\bar Y}{\\bar X}.

Delta-method variance
---------------------
By the multivariate delta method, with sample variances/covariances
``s_x², s_y², s_xy`` (``ddof=1``) and ``n`` units:

.. math::

    \\widehat{\\mathrm{Var}}(\\hat R) \\approx
    \\frac{1}{n \\bar x^2}\\left(s_y^2 + \\hat R^2 s_x^2 - 2 \\hat R s_{xy}\\right).

Equivalently, the per-user linearised value is
``z_i = (Y_i − R X_i) / x̄`` with ``Var(R̂) = Var(z) / n`` asymptotically
(the two expressions agree exactly when the same ``ddof`` convention is used
for ``s_*`` and ``Var(z)``).

Between-arm comparison
----------------------
For independent arms the difference ``Δ = R_t − R_c`` has
``SE(Δ) = sqrt(Var(R_t) + Var(R_c))``; the z-test is ``Δ / SE(Δ)`` and the
Wald CI is ``Δ ± z_{1−α/2} SE(Δ)``.  Relative lift ``R_t / R_c − 1`` uses the
delta method on the log ratio:
``SE(log R) ≈ sqrt(Var(R)) / R``.

References
----------
Deng, A., Knoblich, U. & Lu, J. (2018). Applying the delta method in metric
analytics — a practical and scalable approach for large scale online
controlled experiments. *KDD*.
Kohavi, Tang & Xu (2020). *Trustworthy Online Controlled Experiments*.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._base import BaseResult

__all__ = [
    "DeltaRatioResult",
    "RatioABResult",
    "delta_method_ratio",
    "delta_method_ratio_from_summary",
    "ratio_ab_test",
    "ratio_ab_test_from_summary",
]


@dataclass
class DeltaRatioResult(BaseResult):
    """Delta-method estimate for a single-arm ratio metric."""

    n: int
    estimate: float
    se: float
    variance: float
    ci_lower: float
    ci_upper: float
    alpha: float
    mean_x: float
    mean_y: float
    sum_y: float
    sum_x: float
    linearized_se: float
    warning: str | None


@dataclass
class RatioABResult(BaseResult):
    """Two-arm comparison of ratio metrics (treatment minus control)."""

    n_treatment: int
    n_control: int
    estimate_treatment: float
    estimate_control: float
    se_treatment: float
    se_control: float
    variance_treatment: float
    variance_control: float
    diff: float
    se: float
    z_stat: float
    p_value: float
    alpha: float
    ci_lower: float
    ci_upper: float
    relative_lift: float
    relative_lift_ci_lower: float
    relative_lift_ci_upper: float
    treatment: DeltaRatioResult
    control: DeltaRatioResult


def delta_method_ratio(
    y: Sequence[float] | np.ndarray,
    x: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> DeltaRatioResult:
    """Estimate a ratio metric and its delta-method CI for one arm.

    Parameters
    ----------
    y : array-like
        Per-unit numerator values (e.g. clicks, revenue).
    x : array-like
        Per-unit denominator values (e.g. sessions, visitors); non-negative
        with positive mean.
    alpha : float, default 0.05
        CI level is ``1 − alpha`` (normal approximation).

    Returns
    -------
    DeltaRatioResult
        Ratio estimate ``R̂ = ȳ / x̄``, SE, variance, Wald CI, and the
        equivalent per-user linearisation SE for cross-checking.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y_arr = np.asarray(y, dtype=float).ravel()
    x_arr = np.asarray(x, dtype=float).ravel()
    if y_arr.size != x_arr.size:
        raise ValueError("y and x must have the same length")
    n = int(y_arr.size)
    if n < 2:
        raise ValueError("need at least two observations")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(x_arr))):
        raise ValueError("y and x must be finite")
    xbar = float(np.mean(x_arr))
    ybar = float(np.mean(y_arr))
    if xbar <= 0:
        raise ValueError("mean of x must be positive (E[X] > 0 required)")
    if np.any(x_arr < 0):
        raise ValueError("denominator x must be non-negative")

    ratio = ybar / xbar
    s_x2 = float(np.var(x_arr, ddof=1))
    s_y2 = float(np.var(y_arr, ddof=1))
    s_xy = float(np.cov(x_arr, y_arr, ddof=1)[0, 1])
    var_ratio = (s_y2 + ratio**2 * s_x2 - 2 * ratio * s_xy) / (n * xbar**2)
    var_ratio = max(float(var_ratio), 0.0)
    se = float(np.sqrt(var_ratio))

    # Equivalent linearised per-unit values z_i = (Y_i - R X_i) / xbar.
    z = (y_arr - ratio * x_arr) / xbar
    lin_var = float(np.var(z, ddof=1)) / n
    lin_se = float(np.sqrt(max(lin_var, 0.0)))

    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    warning = None
    if n < 30:
        warning = "Small sample (n < 30); delta-method normal approximation may be poor."

    return DeltaRatioResult(
        n=n,
        estimate=float(ratio),
        se=se,
        variance=var_ratio,
        ci_lower=float(ratio - z_crit * se),
        ci_upper=float(ratio + z_crit * se),
        alpha=float(alpha),
        mean_x=xbar,
        mean_y=ybar,
        sum_y=float(np.sum(y_arr)),
        sum_x=float(np.sum(x_arr)),
        linearized_se=lin_se,
        warning=warning,
    )


def delta_method_ratio_from_summary(
    n: int,
    mean_x: float,
    mean_y: float,
    var_x: float,
    var_y: float,
    cov_xy: float,
    alpha: float = 0.05,
) -> DeltaRatioResult:
    """Delta-method ratio estimate and CI from arm-level summary statistics.

    Parameters
    ----------
    n : int
        Number of units in the arm.
    mean_x, mean_y : float
        Sample means ``x̄``, ``ȳ`` (``mean_x > 0``).
    var_x, var_y, cov_xy : float
        Sample variance/covariance with ``ddof=1``.
    alpha : float, default 0.05
        Confidence level ``1 − alpha``.

    Notes
    -----
    Uses the same variance formula as :func:`delta_method_ratio`:
    ``Var(R̂) = (var_y + R̂² var_x − 2 R̂ cov_xy) / (n x̄²)``.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n < 2:
        raise ValueError("need at least two observations")
    if not np.all(np.isfinite([mean_x, mean_y, var_x, var_y, cov_xy])):
        raise ValueError("summary statistics must be finite")
    if mean_x <= 0:
        raise ValueError("mean of x must be positive (E[X] > 0 required)")
    if var_x < 0 or var_y < 0:
        raise ValueError("variances must be non-negative")
    ratio_val = float(mean_y) / float(mean_x)
    var_ratio = (
        float(var_y)
        + ratio_val**2 * float(var_x)
        - 2 * ratio_val * float(cov_xy)
    ) / (int(n) * float(mean_x) ** 2)
    var_ratio = max(float(var_ratio), 0.0)
    se = float(np.sqrt(var_ratio))
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    warning = None
    if n < 30:
        warning = "Small sample (n < 30); delta-method normal approximation may be poor."
    return DeltaRatioResult(
        n=int(n),
        estimate=ratio_val,
        se=se,
        variance=var_ratio,
        ci_lower=float(ratio_val - z_crit * se),
        ci_upper=float(ratio_val + z_crit * se),
        alpha=float(alpha),
        mean_x=float(mean_x),
        mean_y=float(mean_y),
        sum_y=float(mean_y) * int(n),
        sum_x=float(mean_x) * int(n),
        linearized_se=se,
        warning=warning,
    )


def _ratio_ab_from_arm_results(
    t_res: DeltaRatioResult, c_res: DeltaRatioResult, alpha: float
) -> RatioABResult:
    """Combine two single-arm delta-method results into an A/B comparison."""
    diff = t_res.estimate - c_res.estimate
    se = float(np.sqrt(t_res.variance + c_res.variance))
    if se > 0:
        z_stat = float(diff / se)
        p_value = float(2 * stats.norm.sf(abs(z_stat)))
    elif diff != 0:
        z_stat = float(np.sign(diff) * np.inf)
        p_value = 0.0
    else:
        z_stat, p_value = 0.0, 1.0
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    ci_lo, ci_hi = diff - z_crit * se, diff + z_crit * se

    if t_res.estimate > 0 and c_res.estimate > 0:
        lift = t_res.estimate / c_res.estimate - 1.0
        se_log = float(
            np.sqrt(t_res.variance / t_res.estimate**2 + c_res.variance / c_res.estimate**2)
        )
        log_ratio = float(np.log(t_res.estimate / c_res.estimate))
        rel_lo = float(np.exp(log_ratio - z_crit * se_log) - 1.0)
        rel_hi = float(np.exp(log_ratio + z_crit * se_log) - 1.0)
    else:
        lift = float("nan")
        rel_lo, rel_hi = float("nan"), float("nan")

    return RatioABResult(
        n_treatment=t_res.n,
        n_control=c_res.n,
        estimate_treatment=t_res.estimate,
        estimate_control=c_res.estimate,
        se_treatment=t_res.se,
        se_control=c_res.se,
        variance_treatment=t_res.variance,
        variance_control=c_res.variance,
        diff=float(diff),
        se=se,
        z_stat=z_stat,
        p_value=float(p_value),
        alpha=float(alpha),
        ci_lower=float(ci_lo),
        ci_upper=float(ci_hi),
        relative_lift=float(lift),
        relative_lift_ci_lower=rel_lo,
        relative_lift_ci_upper=rel_hi,
        treatment=t_res,
        control=c_res,
    )


def ratio_ab_test_from_summary(
    n_t: int,
    mean_x_t: float,
    mean_y_t: float,
    var_x_t: float,
    var_y_t: float,
    cov_xy_t: float,
    n_c: int,
    mean_x_c: float,
    mean_y_c: float,
    var_x_c: float,
    var_y_c: float,
    cov_xy_c: float,
    alpha: float = 0.05,
) -> RatioABResult:
    """Two-arm ratio comparison from arm-level summary statistics.

    See :func:`delta_method_ratio_from_summary` for parameter definitions.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    t_res = delta_method_ratio_from_summary(
        n_t, mean_x_t, mean_y_t, var_x_t, var_y_t, cov_xy_t, alpha=alpha
    )
    c_res = delta_method_ratio_from_summary(
        n_c, mean_x_c, mean_y_c, var_x_c, var_y_c, cov_xy_c, alpha=alpha
    )
    return _ratio_ab_from_arm_results(t_res, c_res, alpha)


def ratio_ab_test(
    y_t: Sequence[float] | np.ndarray,
    x_t: Sequence[float] | np.ndarray,
    y_c: Sequence[float] | np.ndarray,
    x_c: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> RatioABResult:
    """Compare ratio metrics across treatment and control arms via delta method.

    Parameters
    ----------
    y_t, x_t : array-like
        Treatment-arm numerator and denominator per unit.
    y_c, x_c : array-like
        Control-arm numerator and denominator per unit.
    alpha : float, default 0.05
        Significance level; CIs cover ``1 − alpha``.

    Returns
    -------
    RatioABResult
        Per-arm estimates, absolute difference ``R_t − R_c`` with SE/CI/z-test
        p-value, relative lift with log-delta CI, and per-arm results.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    t_res = delta_method_ratio(y_t, x_t, alpha=alpha)
    c_res = delta_method_ratio(y_c, x_c, alpha=alpha)
    return _ratio_ab_from_arm_results(t_res, c_res, alpha)
