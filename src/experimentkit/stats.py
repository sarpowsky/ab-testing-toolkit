"""Shared frequentist helpers for two-arm A/B tests.

All functions treat arm labels explicitly and define effects as
``treatment − control``.  Two-sided z/t confidence intervals are reported at
level ``1 − alpha``.  Formulas follow the standard large-sample / Welch
presentations in Kohavi, Tang & Xu (2020, *Trustworthy Online Controlled
Experiments*) and Fleiss, Levin & Paik (2003, *Statistical Methods for Rates
and Proportions*).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ._base import BaseResult

__all__ = [
    "ProportionTestResult",
    "MeanTestResult",
    "BootstrapCIResult",
    "two_proportion_test",
    "two_sample_mean_test",
    "bootstrap_ci",
    "ObservedPowerResult",
    "power_for_observed",
    "wilson_interval",
]


def _validate_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


@dataclass
class ProportionTestResult(BaseResult):
    """Result of a two-proportion test (treatment minus control).

    Attributes
    ----------
    rate_treatment, rate_control : float
        Observed conversion rates ``x_t / n_t`` and ``x_c / n_c``.
    diff, diff_pp : float
        Absolute difference ``rate_treatment - rate_control`` and in percentage points.
    relative_lift : float
        ``(rate_treatment - rate_control) / rate_control`` (relative effect).
    se_pooled, se_unpooled : float
        Standard errors used for the hypothesis test (pooled) and CI (unpooled).
    z_stat, p_value : float
        Pooled two-proportion z-test statistic and p-value.
    ci_lower, ci_upper : float
        Unpooled Wald CI for the absolute difference at ``1 − alpha``.
    newcombe_ci_lower, newcombe_ci_upper : float
        Newcombe (1998) hybrid Wilson-score CI for the difference.
    relative_lift_ci_lower, relative_lift_ci_upper : float
        Delta-method log-ratio CI for ``rate_treatment / rate_control − 1``.
    """

    n_treatment: int
    x_treatment: int
    n_control: int
    x_control: int
    rate_treatment: float
    rate_control: float
    diff: float
    diff_pp: float
    relative_lift: float
    se_pooled: float
    se_unpooled: float
    z_stat: float
    p_value: float
    alpha: float
    alternative: str
    ci_lower: float
    ci_upper: float
    newcombe_ci_lower: float
    newcombe_ci_upper: float
    relative_lift_ci_lower: float
    relative_lift_ci_upper: float


def wilson_interval(x: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    Parameters
    ----------
    x : float
        Number of successes.
    n : float
        Number of trials (> 0).
    alpha : float, default 0.05
        CI level is ``1 − alpha``.

    Formula: ``(p̂ + z²/(2n) ± z √(p̂(1−p̂)/n + z²/(4n²))) / (1 + z²/n)``
    with ``z = Φ⁻¹(1 − α/2)``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= x <= n:
        raise ValueError("x must satisfy 0 <= x <= n")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    z = float(stats.norm.ppf(1 - alpha / 2))
    return _wilson_interval(x, n, z)


def _wilson_interval(x: float, n: float, z: float) -> tuple[float, float]:
    """Wilson score interval for a proportion given z critical value."""
    p = x / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def two_proportion_test(
    x_t: int,
    n_t: int,
    x_c: int,
    n_c: int,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> ProportionTestResult:
    """Compare two independent proportions with a pooled z-test and CIs.

    Parameters
    ----------
    x_t, n_t, x_c, n_c : int
        Success counts and sample sizes for treatment and control arms.
    alpha : float, default 0.05
        Significance level; CIs have coverage ``1 − alpha``.
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'
        Alternative hypothesis for the pooled z-test.

    Notes
    -----
    Pooled variance under H0: ``p̄(1 − p̄)(1/n_t + 1/n_c)`` where
    ``p̄ = (x_t + x_c) / (n_t + n_c)``.  The test statistic is
    ``z = (p̂_t − p̂_c) / SE_pooled``.

    The primary confidence interval uses the unpooled Wald standard error
    ``SE = sqrt(p̂_t(1−p̂_t)/n_t + p̂_c(1−p̂_c)/n_c)``.  Because Wald intervals
    can misbehave for rare events, the Newcombe (1998) hybrid Wilson-score
    interval is also returned.  Relative lift uses the delta method on
    ``log(p̂_t / p̂_c)``:
    ``SE(log ratio) = sqrt((1−p̂_t)/(n_t p̂_t) + (1−p̂_c)/(n_c p̂_c))``.
    """
    _validate_alpha(alpha)
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    for name, x, n in (("treatment", x_t, n_t), ("control", x_c, n_c)):
        if not (float(x).is_integer() and float(n).is_integer()):
            raise ValueError(f"{name} successes and sample size must be whole numbers")
        if n <= 0:
            raise ValueError(f"{name} sample size must be positive")
        if not 0 <= x <= n:
            raise ValueError(f"{name} successes must satisfy 0 <= x <= n")
    x_t, n_t, x_c, n_c = int(x_t), int(n_t), int(x_c), int(n_c)

    p_t = x_t / n_t
    p_c = x_c / n_c
    diff = p_t - p_c
    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pooled = float(np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c)))
    se_unpooled = float(np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c))

    if se_pooled == 0.0:
        z_stat, p_value = 0.0, 1.0
    else:
        z_stat = float(diff / se_pooled)
        if alternative == "two-sided":
            p_value = float(2 * stats.norm.sf(abs(z_stat)))
        elif alternative == "greater":
            p_value = float(stats.norm.sf(z_stat))
        else:
            p_value = float(stats.norm.cdf(z_stat))

    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    ci_lower = diff - z_crit * se_unpooled
    ci_upper = diff + z_crit * se_unpooled

    # Newcombe (1998) method 10: combine arm-level Wilson intervals.
    z_w = float(stats.norm.ppf(1 - alpha / 2))
    lt, ut = _wilson_interval(x_t, n_t, z_w)
    lc, uc = _wilson_interval(x_c, n_c, z_w)
    d_lo = diff - np.sqrt((p_t - lt) ** 2 + (uc - p_c) ** 2)
    d_hi = diff + np.sqrt((ut - p_t) ** 2 + (p_c - lc) ** 2)

    if p_t > 0 and p_c > 0:
        se_log = float(np.sqrt((1 - p_t) / (n_t * p_t) + (1 - p_c) / (n_c * p_c)))
        rel_lift = p_t / p_c - 1
        rel_lo = float(np.exp(np.log(p_t / p_c) - z_crit * se_log) - 1)
        rel_hi = float(np.exp(np.log(p_t / p_c) + z_crit * se_log) - 1)
    elif p_c > 0:
        rel_lift = -1.0
        rel_lo, rel_hi = -1.0, float(np.nan)
    else:
        rel_lift = float(np.nan)
        rel_lo, rel_hi = float(np.nan), float(np.nan)

    return ProportionTestResult(
        n_treatment=n_t,
        x_treatment=x_t,
        n_control=n_c,
        x_control=x_c,
        rate_treatment=float(p_t),
        rate_control=float(p_c),
        diff=float(diff),
        diff_pp=float(diff * 100),
        relative_lift=float(rel_lift),
        se_pooled=se_pooled,
        se_unpooled=se_unpooled,
        z_stat=z_stat,
        p_value=float(p_value),
        alpha=float(alpha),
        alternative=alternative,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        newcombe_ci_lower=float(d_lo),
        newcombe_ci_upper=float(d_hi),
        relative_lift_ci_lower=rel_lo,
        relative_lift_ci_upper=rel_hi,
    )


@dataclass
class MeanTestResult(BaseResult):
    """Result of a two-sample mean test (treatment minus control)."""

    n_treatment: int
    n_control: int
    mean_treatment: float
    mean_control: float
    sd_treatment: float
    sd_control: float
    diff: float
    se: float
    df: float
    t_stat: float
    p_value: float
    alpha: float
    equal_var: bool
    ci_lower: float
    ci_upper: float
    relative_lift: float
    relative_lift_ci_lower: float
    relative_lift_ci_upper: float
    mannwhitney_p_value: float | None
    hodges_lehmann_estimate: float | None
    mannwhitney_ci_lower: float | None
    mannwhitney_ci_upper: float | None


def two_sample_mean_test(
    y_t: Sequence[float] | np.ndarray,
    y_c: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    equal_var: bool = False,
    mannwhitney: bool = False,
) -> MeanTestResult:
    """Compare two independent means with Welch's (or pooled) t-test.

    Parameters
    ----------
    y_t, y_c : array-like
        Treatment and control observations.
    alpha : float, default 0.05
        Significance level.
    equal_var : bool, default False
        If False use Welch's t-test with Satterthwaite degrees of freedom; if
        True use the pooled-variance Student t-test.
    mannwhitney : bool, default False
        If True also run the Mann–Whitney U rank test with a Hodges–Lehmann
        shift estimate and distribution-free CI (normal approximation).

    Notes
    -----
    Welch: ``t = (ȳ_t − ȳ_c) / sqrt(s_t²/n_t + s_c²/n_c)`` with
    ``df = (s_t²/n_t + s_c²/n_c)² / ((s_t²/n_t)²/(n_t−1) + (s_c²/n_c)²/(n_c−1))``.
    CI uses ``(ȳ_t − ȳ_c) ± t_{1−α/2, df} · SE``.
    """
    _validate_alpha(alpha)
    arr_t = np.asarray(y_t, dtype=float)
    arr_c = np.asarray(y_c, dtype=float)
    if arr_t.size < 2 or arr_c.size < 2:
        raise ValueError("each arm needs at least two observations")
    if not (np.isfinite(arr_t).all() and np.isfinite(arr_c).all()):
        raise ValueError("observations must be finite")

    n_t, n_c = arr_t.size, arr_c.size
    m_t, m_c = float(arr_t.mean()), float(arr_c.mean())
    v_t, v_c = float(arr_t.var(ddof=1)), float(arr_c.var(ddof=1))
    diff = m_t - m_c

    if equal_var:
        df = float(n_t + n_c - 2)
        sp2 = ((n_t - 1) * v_t + (n_c - 1) * v_c) / df
        se = float(np.sqrt(sp2 * (1 / n_t + 1 / n_c)))
    else:
        a, b = v_t / n_t, v_c / n_c
        se = float(np.sqrt(a + b))
        if a + b == 0:
            df = float(n_t + n_c - 2)
        else:
            df = float((a + b) ** 2 / (a**2 / (n_t - 1) + b**2 / (n_c - 1)))

    if se == 0.0:
        if diff == 0.0:
            t_stat, p_value = 0.0, 1.0
        else:
            t_stat = float(np.sign(diff) * np.inf)
            p_value = 0.0
    else:
        t_stat = float(diff / se)
        p_value = float(2 * stats.t.sf(abs(t_stat), df))

    t_crit = float(stats.t.ppf(1 - alpha / 2, df))
    ci_lower, ci_upper = diff - t_crit * se, diff + t_crit * se

    if m_c != 0:
        rel = diff / abs(m_c)
        # Delta method for ratio of means (independent arms).
        se_rel = float(np.sqrt(v_t / n_t + (m_t / m_c) ** 2 * v_c / n_c) / abs(m_c))
        rel_lo, rel_hi = rel - t_crit * se_rel, rel + t_crit * se_rel
    else:
        rel, rel_lo, rel_hi = float("nan"), float("nan"), float("nan")

    mw_p = mw_est = mw_lo = mw_hi = None
    if mannwhitney:
        res = stats.mannwhitneyu(arr_t, arr_c, alternative="two-sided")
        mw_p = float(res.pvalue)
        # Hodges–Lehmann estimate: median of all pairwise differences, with a
        # normal-approximation distribution-free CI on the location shift.
        shift, lo, hi = hodges_lehmann_shift(arr_t, arr_c, alpha=alpha)
        mw_est, mw_lo, mw_hi = shift, lo, hi

    return MeanTestResult(
        n_treatment=int(n_t),
        n_control=int(n_c),
        mean_treatment=m_t,
        mean_control=m_c,
        sd_treatment=float(np.sqrt(v_t)),
        sd_control=float(np.sqrt(v_c)),
        diff=float(diff),
        se=se,
        df=df,
        t_stat=t_stat,
        p_value=float(p_value),
        alpha=float(alpha),
        equal_var=bool(equal_var),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        relative_lift=float(rel),
        relative_lift_ci_lower=float(rel_lo),
        relative_lift_ci_upper=float(rel_hi),
        mannwhitney_p_value=mw_p,
        hodges_lehmann_estimate=mw_est,
        mannwhitney_ci_lower=None if mw_lo is None else float(mw_lo),
        mannwhitney_ci_upper=None if mw_hi is None else float(mw_hi),
    )


def _count_pairs_le(
    sorted_t: np.ndarray, sorted_c: np.ndarray, d: float
) -> int:
    """Count pairs ``(i, j)`` with ``t_i − c_j <= d`` in O(n_c log n_t)."""
    return int(np.searchsorted(sorted_t, sorted_c + d, side="right").sum())


def _pairwise_diff_order_stat(
    sorted_t: np.ndarray, sorted_c: np.ndarray, k: int
) -> float:
    """Return the ``k``-th smallest pairwise difference ``t_i − c_j`` (1-based).

    Uses binary search over the difference value with O(n log n) counting per
    iteration, so memory is O(n_t + n_c) instead of the O(n_t n_c) matrix of
    all pairwise differences.  Ties return the common difference value.
    """
    lo = float(sorted_t[0] - sorted_c[-1])
    hi = float(sorted_t[-1] - sorted_c[0])
    if k <= 1:
        return lo
    if k >= sorted_t.size * sorted_c.size:
        return hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _count_pairs_le(sorted_t, sorted_c, mid) >= k:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-12 * max(1.0, abs(lo), abs(hi)):
            break
    return float(hi)


def hodges_lehmann_shift(
    y_t: np.ndarray, y_c: np.ndarray, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Hodges–Lehmann location-shift estimate and distribution-free CI.

    The estimator is ``median{ y_t,i − y_c,j }`` (average of the two middle
    order statistics when ``n_t n_c`` is even).  The CI uses the normal
    approximation to the Mann–Whitney distribution: with ``N = n_t + n_c``,
    ``E[U] = n_t n_c / 2``, ``Var[U] = n_t n_c (N + 1) / 12``, and order
    statistics of the pairwise differences at ranks
    ``n_t n_c / 2 ± z_{1−α/2} sqrt(Var[U])``.  Order statistics are found by
    binary search over pairwise differences in O(n log n) memory/time per
    evaluation, so the function scales to ~100k observations per arm.
    """
    arr_t = np.sort(np.asarray(y_t, dtype=float).ravel())
    arr_c = np.sort(np.asarray(y_c, dtype=float).ravel())
    if arr_t.size == 0 or arr_c.size == 0:
        raise ValueError("both samples must be non-empty")
    n_t, n_c = arr_t.size, arr_c.size
    total = n_t * n_c
    if total % 2 == 1:
        shift = _pairwise_diff_order_stat(arr_t, arr_c, (total + 1) // 2)
    else:
        k1 = total // 2
        k2 = k1 + 1
        shift = 0.5 * (
            _pairwise_diff_order_stat(arr_t, arr_c, k1)
            + _pairwise_diff_order_stat(arr_t, arr_c, k2)
        )
    N = n_t + n_c
    sd = float(np.sqrt(n_t * n_c * (N + 1) / 12.0))
    z = float(stats.norm.ppf(1 - alpha / 2))
    k_lo = max(1, int(np.floor(total / 2 - z * sd - 0.5)))
    k_hi = min(total, int(np.ceil(total / 2 + z * sd + 0.5)))
    lo = _pairwise_diff_order_stat(arr_t, arr_c, k_lo)
    hi = _pairwise_diff_order_stat(arr_t, arr_c, k_hi)
    return float(shift), float(lo), float(hi)


@dataclass
class BootstrapCIResult(BaseResult):
    """Percentile bootstrap confidence interval."""

    estimate: float
    ci_lower: float
    ci_upper: float
    se: float
    reps: int
    seed: int
    alpha: float


def bootstrap_ci(
    stat_fn: Callable[..., float],
    data: np.ndarray | Sequence[np.ndarray] | tuple[np.ndarray, ...],
    reps: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    paired: bool = False,
) -> BootstrapCIResult:
    """Non-parametric percentile bootstrap CI for an arbitrary statistic.

    Parameters
    ----------
    stat_fn : callable
        Statistic computed from the sample(s).  If ``data`` is a tuple/list of
        arrays, called as ``stat_fn(*samples)``; if ``data`` is a single array,
        called as ``stat_fn(sample)``.
    data : array-like or sequence of array-likes
        One sample or a sequence of samples.
    reps : int, default 2000
        Number of bootstrap resamples.
    seed : int, default 42
        Seed for the deterministic RNG (``numpy.random.default_rng``).
    alpha : float, default 0.05
        CI level is ``1 − alpha`` (percentile method).
    paired : bool, default False
        When ``data`` holds multiple arrays: if True, resample the same row
        indices across all arrays (paired/unit-level data such as a ratio
        metric ``(y_i, x_i)``); if False, resample each array independently
        (independent samples).

    Returns
    -------
    BootstrapCIResult
        Point estimate on the original data, percentile CI, bootstrap SE.
    """
    _validate_alpha(alpha)
    if reps < 1:
        raise ValueError("reps must be >= 1")
    rng = np.random.default_rng(seed)

    def _is_multi(obj: object) -> bool:
        if isinstance(obj, tuple):
            return True
        if isinstance(obj, list) and obj and all(np.ndim(item) >= 1 for item in obj):
            return True
        return False

    if _is_multi(data):
        samples = [np.asarray(item) for item in data]  # type: ignore[union-attr]
        if any(s.size == 0 for s in samples):
            raise ValueError("samples must be non-empty")
        estimate = float(stat_fn(*samples))
        if paired and len({s.shape[0] for s in samples}) != 1:
            raise ValueError("paired resampling requires equal-length arrays")
        boots = np.empty(reps, dtype=float)
        for b in range(reps):
            if paired:
                idx = rng.integers(0, samples[0].shape[0], size=samples[0].shape[0])
                resampled = [s[idx] for s in samples]
            else:
                resampled = [s[rng.integers(0, s.shape[0], size=s.shape[0])] for s in samples]
            boots[b] = float(stat_fn(*resampled))
    else:
        sample = np.asarray(data)
        if sample.ndim == 0 or sample.size == 0:
            raise ValueError("sample must be a non-empty array")
        estimate = float(stat_fn(sample))
        boots = np.empty(reps, dtype=float)
        for b in range(reps):
            idx = rng.integers(0, sample.shape[0], size=sample.shape[0])
            boots[b] = float(stat_fn(sample[idx]))

    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return BootstrapCIResult(
        estimate=estimate,
        ci_lower=lo,
        ci_upper=hi,
        se=float(np.std(boots, ddof=1)) if reps > 1 else 0.0,
        reps=int(reps),
        seed=int(seed),
        alpha=float(alpha),
    )


@dataclass
class ObservedPowerResult(BaseResult):
    """Observed z-test summary and post-hoc power for a given effect/SE."""

    effect: float
    se: float
    z_stat: float
    p_value: float
    alpha: float
    alternative: str
    achieved_power: float
    significant: bool


def power_for_observed(
    effect: float,
    se: float,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> ObservedPowerResult:
    """Post-hoc normal power for an observed effect and standard error.

    Convenience wrapper for reporting; note that post-hoc power computed from
    the observed effect is not a substitute for a priori power / MDE planning.
    ``achieved_power`` is the probability that a z-test at ``alpha`` would
    reject given the observed effect as the true effect.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if se <= 0:
        raise ValueError("se must be positive")
    if alternative not in {"two-sided", "greater", "less", "one-sided"}:
        raise ValueError("alternative must be 'two-sided', 'greater', 'less' or 'one-sided'")
    z = float(effect / se)
    if alternative == "two-sided":
        z_crit = float(stats.norm.ppf(1 - alpha / 2))
        p_value = float(2 * stats.norm.sf(abs(z)))
        power = float(stats.norm.cdf(abs(z) - z_crit) + stats.norm.cdf(-abs(z) - z_crit))
    elif alternative in {"greater", "one-sided"}:
        z_crit = float(stats.norm.ppf(1 - alpha))
        p_value = float(stats.norm.sf(z))
        power = float(stats.norm.cdf(z - z_crit))
    else:
        z_crit = float(stats.norm.ppf(1 - alpha))
        p_value = float(stats.norm.cdf(z))
        power = float(stats.norm.cdf(-z - z_crit))
    return ObservedPowerResult(
        effect=float(effect),
        se=float(se),
        z_stat=z,
        p_value=p_value,
        alpha=float(alpha),
        alternative=alternative,
        achieved_power=power,
        significant=bool(p_value < alpha),
    )
