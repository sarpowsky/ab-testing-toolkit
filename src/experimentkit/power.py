"""Power analysis and sample-size planning for two-arm A/B tests.

Formulas
--------
Two-sided test at significance level ``alpha`` with target power ``1 − beta``,
allocation ratio ``r = n_treatment / n_control``, and effect defined as
``treatment − control``.

**Continuous / mean metric** (two-sample normal approximation, common sd σ):
``n_control = (z_{1−α/2} + z_{1−β})² σ² (1 + 1/r) / δ²``.

**Binary / proportion metric** (Fleiss–Levin–Paik normal approximation):
with pooled rate ``p̄ = (r p_t + p_c) / (1 + r)``,
``n_control = [z_{1−α/2} √(p̄(1−p̄)(1 + 1/r)) + z_{1−β} √(p_t(1−p_t)/r + p_c(1−p_c))]² / (p_t − p_c)²``.
For equal allocation ``r = 1`` this reduces to the familiar
``[z_{1−α/2} √(2p̄(1−p̄)) + z_{1−β} √(p_t q_t + p_c q_c)]² / (p_t − p_c)²``.

``n_control`` is the control-arm size; the treatment arm receives
``ceil(r · n_control)`` subjects (equal arms when ``r = 1``).  Achieved power is
evaluated under the alternative normal approximation after rounding sample
sizes up.  MDE for fixed ``n`` inverts the same power formula by root finding.

References
----------
Fleiss, Levin & Paik (2003), *Statistical Methods for Rates and Proportions*.
Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*.
Statsmodels ``stats.power`` (cross-checked in tests).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import optimize, stats

from ._base import BaseResult

__all__ = [
    "PowerResult",
    "power_two_proportions",
    "power_two_means",
    "min_detectable_effect_proportion",
    "min_detectable_effect_mean",
    "n_for_power",
    "simulate_power",
]

Alternative = Literal["two-sided", "greater", "less"]


@dataclass
class PowerResult(BaseResult):
    """Power / sample-size result for a two-arm test.

    ``n_per_arm`` is the control-arm sample size (equal-arm size when
    ``ratio = 1``); treatment-arm size is ``n_treatment``.
    """

    metric: str
    baseline: float
    alternative_value: float
    mde: float
    mde_relative: float | None
    alpha: float
    target_power: float
    achieved_power: float
    ratio: float
    alternative: str
    n_per_arm: int
    n_control: int
    n_treatment: int
    n_total: int


def _validate_design(alpha: float, power: float, ratio: float, alternative: str) -> bool:
    """Validate design inputs and return True if the alternative is two-sided."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not 0 < power < 1:
        raise ValueError(f"power must be in (0, 1), got {power}")
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")
    if alternative not in {"two-sided", "greater", "less", "one-sided"}:
        raise ValueError("alternative must be 'two-sided', 'greater', 'less' or 'one-sided'")
    return alternative == "two-sided"


def _z_crit(alpha: float, two_sided: bool) -> float:
    return float(stats.norm.ppf(1 - alpha / 2 if two_sided else 1 - alpha))


def n_for_power(
    power_at_n: Callable[[int], float],
    target_power: float = 0.8,
    n_min: int = 2,
    n_max: int = 50_000_000,
) -> int:
    """Smallest integer per-arm n whose achieved power reaches ``target_power``.

    Parameters
    ----------
    power_at_n : callable
        Monotone non-decreasing function mapping an integer control-arm sample
        size to achieved power in [0, 1].
    target_power : float
        Desired power (e.g. 0.8).
    n_min, n_max : int
        Search bounds.

    Returns
    -------
    int
        Minimal n in ``[n_min, n_max]`` with ``power_at_n(n) >= target_power``.
    """
    if not 0 < target_power < 1:
        raise ValueError("target_power must be in (0, 1)")
    if power_at_n(n_min) >= target_power:
        return int(n_min)
    if power_at_n(n_max) < target_power:
        raise ValueError(f"target power {target_power} not reachable for n <= {n_max}")
    lo, hi = n_min, n_max
    while lo < hi:
        mid = (lo + hi) // 2
        if power_at_n(mid) >= target_power:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def _power_from_signed_effect(
    signed_z: float, z_crit: float, alternative: str
) -> float:
    """Power from signed standardised effect ``(effect) / SE``.

    For a two-sided test both tails count.  For one-sided tests the effect
    direction must match the alternative: ``'greater'``/``'one-sided'`` reject
    for large positive z, ``'less'`` for large negative z; an effect pointing
    the wrong way therefore yields (near-)zero power.
    """
    if alternative == "two-sided":
        return float(
            stats.norm.cdf(signed_z - z_crit) + stats.norm.cdf(-signed_z - z_crit)
        )
    if alternative in {"greater", "one-sided"}:
        return float(stats.norm.cdf(signed_z - z_crit))
    if alternative == "less":
        return float(stats.norm.cdf(-signed_z - z_crit))
    raise ValueError(f"unknown alternative: {alternative!r}")


def _power_proportions(
    n_control: int,
    p_t: float,
    p_c: float,
    alpha: float,
    ratio: float,
    alternative: str = "two-sided",
) -> float:
    """Normal-approximation power for a two-proportion test at given n.

    The critical value uses the pooled-null standard error (matching the
    pooled z-test in ``stats.two_proportion_test`` and the Fleiss planning
    formula); the alternative distribution uses the unpooled standard error.
    """
    n_t = max(1, int(np.ceil(ratio * n_control)))
    n_c = max(1, int(n_control))
    se_alt = float(np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c))
    if se_alt == 0:
        return 0.0
    p_bar = (n_t * p_t + n_c * p_c) / (n_t + n_c)
    se_null = float(np.sqrt(p_bar * (1 - p_bar) * (1 / n_t + 1 / n_c)))
    two_sided = alternative == "two-sided"
    z_crit = _z_crit(alpha, two_sided)
    # Effective critical value in units of the alternative SE.
    crit = z_crit * se_null / se_alt
    signed_z = (p_t - p_c) / se_alt
    if two_sided:
        return float(
            stats.norm.cdf(signed_z - crit) + stats.norm.cdf(-signed_z - crit)
        )
    if alternative in {"greater", "one-sided"}:
        return float(stats.norm.cdf(signed_z - crit))
    if alternative == "less":
        return float(stats.norm.cdf(-signed_z - crit))
    raise ValueError(f"unknown alternative: {alternative!r}")


def _power_means(
    n_control: int,
    delta: float,
    sigma: float,
    alpha: float,
    ratio: float,
    alternative: str = "two-sided",
) -> float:
    """Normal-approximation power for a two-sample mean test at given n.

    ``delta`` is the signed treatment-minus-control mean difference.
    """
    n_q = max(1, int(np.ceil(ratio * n_control)))
    se_alt = float(sigma * np.sqrt(1 / n_q + 1 / max(1, n_control)))
    two_sided = alternative == "two-sided"
    z_crit = _z_crit(alpha, two_sided)
    signed_z = delta / se_alt
    return _power_from_signed_effect(signed_z, z_crit, alternative)


def power_two_proportions(
    p1: float,
    p2: float | None = None,
    mde: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> PowerResult:
    """Plan a two-arm test of proportions (success rates).

    Parameters
    ----------
    p1 : float
        Baseline (control) conversion rate in (0, 1).
    p2 : float, optional
        Treatment conversion rate in (0, 1).  Mutually exclusive with ``mde``.
    mde : float, optional
        Absolute minimum detectable effect ``p2 − p1``.  Use a negative value
        if the treatment rate is lower than baseline.
    alpha : float, default 0.05
        Two-sided (or one-sided per ``alternative``) Type I error rate.
    power : float, default 0.8
        Target power ``1 − beta``.
    ratio : float, default 1.0
        Allocation ratio ``n_treatment / n_control``.
    alternative : {'two-sided', 'greater', 'less', 'one-sided'}, default 'two-sided'

    Returns
    -------
    PowerResult
        ``n_per_arm`` (control arm), ``n_treatment``, ``n_total``, achieved
        power at the rounded sample sizes, MDE (absolute and relative).
    """
    two_sided = _validate_design(alpha, power, ratio, alternative)
    if not 0 < p1 < 1:
        raise ValueError(f"p1 must be in (0, 1), got {p1}")
    if p2 is None and mde is None:
        raise ValueError("provide either p2 or mde")
    if p2 is not None and mde is not None:
        raise ValueError("provide only one of p2 or mde")
    if p2 is None:
        p2 = p1 + float(mde)  # type: ignore[arg-type]
    if not 0 < p2 < 1:
        raise ValueError(f"p2 must be in (0, 1), got {p2}")
    if p1 == p2:
        raise ValueError("p1 and p2 must differ")
    p_t, p_c = float(p2), float(p1)
    delta = abs(p_t - p_c)
    if not two_sided:
        if alternative in {"greater", "one-sided"} and p_t <= p_c:
            raise ValueError("alternative 'greater' requires p2 > p1 (positive effect)")
        if alternative == "less" and p_t >= p_c:
            raise ValueError("alternative 'less' requires p2 < p1 (negative effect)")

    z_a = _z_crit(alpha, two_sided)
    z_b = float(stats.norm.ppf(power))
    p_bar = (ratio * p_t + p_c) / (1 + ratio)
    null_var = p_bar * (1 - p_bar) * (1 + 1 / ratio)
    alt_var = p_t * (1 - p_t) / ratio + p_c * (1 - p_c)
    n0 = (z_a * np.sqrt(null_var) + z_b * np.sqrt(alt_var)) ** 2 / delta**2
    n_guess = max(2, int(np.ceil(n0)))

    def pw(n: int) -> float:
        return _power_proportions(n, p_t, p_c, alpha, ratio, alternative)

    # Use the closed-form value as the primary estimate, but search for the
    # smallest n near it that meets the target under the achieved-power formula.
    if pw(n_guess) >= power:
        lo_guess = max(2, int(n_guess * 0.8))
        n_control = n_for_power(pw, power, n_min=lo_guess, n_max=n_guess + 10)
    else:
        n_control = n_for_power(pw, power, n_min=n_guess, n_max=max(n_guess * 2, n_guess + 100))
    n_treatment = int(np.ceil(ratio * n_control))
    achieved = pw(n_control)

    mde_abs = delta
    mde_rel = mde_abs / p_c
    return PowerResult(
        metric="proportion",
        baseline=float(p_c),
        alternative_value=float(p_t),
        mde=float(mde_abs),
        mde_relative=float(mde_rel),
        alpha=float(alpha),
        target_power=float(power),
        achieved_power=float(achieved),
        ratio=float(ratio),
        alternative=alternative,
        n_per_arm=int(n_control),
        n_control=int(n_control),
        n_treatment=n_treatment,
        n_total=int(n_control + n_treatment),
    )


def power_two_means(
    delta: float,
    sigma: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    alternative: str = "two-sided",
    baseline: float = 0.0,
) -> PowerResult:
    """Plan a two-arm test of a continuous mean difference.

    Parameters
    ----------
    delta : float
        Absolute effect size ``μ_t − μ_c`` (must be non-zero).
    sigma : float
        Common within-arm standard deviation (> 0).
    alpha : float, default 0.05
        Significance level.
    power : float, default 0.8
        Target power.
    ratio : float, default 1.0
        Allocation ratio ``n_treatment / n_control``.
    alternative : {'two-sided', 'greater', 'less', 'one-sided'}, default 'two-sided'
    baseline : float, default 0.0
        Control-arm mean (reported in the result and used for relative MDE).

    Returns
    -------
    PowerResult
        ``n_per_arm`` (control arm), ``n_treatment``, ``n_total``, achieved
        power, MDE (absolute and relative to ``baseline`` if non-zero).
    """
    two_sided = _validate_design(alpha, power, ratio, alternative)
    if delta == 0:
        raise ValueError("delta must be non-zero")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    d_abs = abs(float(delta))
    if not two_sided:
        if alternative in {"greater", "one-sided"} and delta <= 0:
            raise ValueError("alternative 'greater' requires delta > 0")
        if alternative == "less" and delta >= 0:
            raise ValueError("alternative 'less' requires delta < 0")

    z_a = _z_crit(alpha, two_sided)
    z_b = float(stats.norm.ppf(power))
    n0 = (z_a + z_b) ** 2 * sigma**2 * (1 + 1 / ratio) / d_abs**2
    n_guess = max(2, int(np.ceil(n0)))

    def pw(n: int) -> float:
        return _power_means(n, float(delta), sigma, alpha, ratio, alternative)

    if pw(n_guess) >= power:
        n_control = n_for_power(pw, power, n_min=max(2, int(n_guess * 0.8)), n_max=n_guess + 10)
    else:
        n_control = n_for_power(pw, power, n_min=n_guess, n_max=max(n_guess * 2, n_guess + 100))
    n_treatment = int(np.ceil(ratio * n_control))
    achieved = pw(n_control)

    mde_rel = d_abs / abs(baseline) if baseline != 0 else None
    return PowerResult(
        metric="mean",
        baseline=float(baseline),
        alternative_value=float(baseline + delta),
        mde=float(d_abs),
        mde_relative=None if mde_rel is None else float(mde_rel),
        alpha=float(alpha),
        target_power=float(power),
        achieved_power=float(achieved),
        ratio=float(ratio),
        alternative=alternative,
        n_per_arm=int(n_control),
        n_control=int(n_control),
        n_treatment=n_treatment,
        n_total=int(n_control + n_treatment),
    )


def min_detectable_effect_proportion(
    p1: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> PowerResult:
    """Minimum detectable absolute effect for a proportion at fixed sample size.

    Solves ``power_proportions(n_per_arm, p1 + direction*mde, p1) = power`` for
    the smallest ``mde > 0`` over feasible directions (upward for ``'greater'``
    / ``'one-sided'``, downward for ``'less'``, either direction for
    ``'two-sided'``) using Brent's method.
    """
    _validate_design(alpha, power, ratio, alternative)
    if not 0 < p1 < 1:
        raise ValueError(f"p1 must be in (0, 1), got {p1}")
    if n_per_arm < 2:
        raise ValueError("n_per_arm must be >= 2")
    if alternative == "less":
        directions = [-1]
    elif alternative in {"greater", "one-sided"}:
        directions = [1]
    else:
        # Convention: MDE is an increase over baseline (p2 = p1 + mde); fall
        # back to a decrease only if no upward effect is detectable.
        directions = [1, -1]

    best: tuple[float, float, float, float] | None = None
    for direction in directions:
        max_mde = (1.0 - p1 if direction > 0 else p1) - 1e-9
        if max_mde <= 0:
            continue

        def f(mde: float, dir_: int = direction) -> float:
            return (
                _power_proportions(
                    int(n_per_arm), p1 + dir_ * mde, p1, alpha, ratio, alternative
                )
                - power
            )

        if f(max_mde) < 0:
            continue
        mde_root = float(optimize.brentq(f, 1e-12, max_mde, xtol=1e-10, rtol=1e-10))
        alt_rate = p1 + direction * mde_root
        achieved = _power_proportions(
            int(n_per_arm), alt_rate, p1, alpha, ratio, alternative
        )
        if best is None or mde_root < best[0]:
            best = (mde_root, alt_rate, achieved, float(direction))
        if alternative == "two-sided":
            break  # prefer upward MDE when feasible
    if best is None:
        raise ValueError("target power unreachable at this sample size")
    mde_root, alt_rate, achieved, _dir = best
    n_t = int(np.ceil(ratio * n_per_arm))
    return PowerResult(
        metric="proportion",
        baseline=float(p1),
        alternative_value=float(alt_rate),
        mde=float(mde_root),
        mde_relative=float(mde_root / p1),
        alpha=float(alpha),
        target_power=float(power),
        achieved_power=float(achieved),
        ratio=float(ratio),
        alternative=alternative,
        n_per_arm=int(n_per_arm),
        n_control=int(n_per_arm),
        n_treatment=int(n_t),
        n_total=int(n_per_arm + n_t),
    )


def min_detectable_effect_mean(
    sigma: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    alternative: str = "two-sided",
    baseline: float = 0.0,
) -> PowerResult:
    """Minimum detectable mean difference at fixed sample size.

    ``mde = (z_{1−α/2} + z_{1−β}) σ √(1/n_control + 1/n_treatment)``.
    """
    two_sided = _validate_design(alpha, power, ratio, alternative)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if n_per_arm < 2:
        raise ValueError("n_per_arm must be >= 2")
    n_t = int(np.ceil(ratio * n_per_arm))
    z_a = _z_crit(alpha, two_sided)
    z_b = float(stats.norm.ppf(power))
    mde = float((z_a + z_b) * sigma * np.sqrt(1 / int(n_per_arm) + 1 / n_t))
    # For a one-sided 'less' test, the detectable effect is in the negative
    # direction; mde is reported as a positive magnitude.
    direction = -1.0 if alternative == "less" else 1.0
    signed_delta = direction * mde
    achieved = _power_means(
        int(n_per_arm), signed_delta, sigma, alpha, ratio, alternative
    )
    return PowerResult(
        metric="mean",
        baseline=float(baseline),
        alternative_value=float(baseline + signed_delta),
        mde=mde,
        mde_relative=float(mde / abs(baseline)) if baseline != 0 else None,
        alpha=float(alpha),
        target_power=float(power),
        achieved_power=float(achieved),
        ratio=float(ratio),
        alternative=alternative,
        n_per_arm=int(n_per_arm),
        n_control=int(n_per_arm),
        n_treatment=n_t,
        n_total=int(n_per_arm + n_t),
    )


def simulate_power(
    metric: str,
    n_per_arm: int,
    effect: float,
    baseline: float = 0.0,
    sigma: float = 1.0,
    alpha: float = 0.05,
    reps: int = 1000,
    seed: int = 42,
    ratio: float = 1.0,
) -> float:
    """Empirical power by Monte Carlo simulation of two-arm trials.

    Useful as a validation sanity check of the analytical formulas in
    ``power_two_proportions`` / ``power_two_means`` (not used for planning).

    Parameters
    ----------
    metric : {'proportion', 'mean'}
        Outcome family.
    n_per_arm : int
        Control-arm sample size; treatment gets ``ceil(ratio * n_per_arm)``.
    effect : float
        For proportions: treatment rate ``p2`` (baseline is control rate).
        For means: treatment mean shift ``delta``.
    baseline : float, default 0.0
        Control rate/mean (for proportions must be in (0, 1)).
    sigma : float, default 1.0
        Within-arm sd for continuous outcomes.
    """
    if reps < 1:
        raise ValueError("reps must be >= 1")
    rng = np.random.default_rng(seed)
    n_c = int(n_per_arm)
    n_t = int(np.ceil(ratio * n_c))
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    rejects = 0
    # Process in batches to bound memory while remaining vectorised.
    batch = max(1, min(reps, int(2_000_000 // max(n_c + n_t, 1))))
    done = 0
    if metric == "proportion":
        p_c = float(baseline)
        p_t = float(effect)
        if not (0 < p_c < 1 and 0 < p_t < 1):
            raise ValueError("proportion rates must be in (0, 1)")
        while done < reps:
            r = min(batch, reps - done)
            x_t = rng.binomial(n_t, p_t, size=r)
            x_c = rng.binomial(n_c, p_c, size=r)
            pt = x_t / n_t
            pc = x_c / n_c
            pp = (x_t + x_c) / (n_t + n_c)
            se = np.sqrt(np.maximum(pp * (1 - pp) * (1 / n_t + 1 / n_c), 1e-18))
            rejects += int(np.sum(np.abs((pt - pc) / se) > z_crit))
            done += r
    elif metric == "mean":
        mu_c = float(baseline)
        mu_t = mu_c + float(effect)
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        while done < reps:
            r = min(batch, reps - done)
            sample_t = rng.normal(mu_t, sigma, size=(r, n_t))
            sample_c = rng.normal(mu_c, sigma, size=(r, n_c))
            m_t = sample_t.mean(axis=1)
            m_c = sample_c.mean(axis=1)
            v_t = sample_t.var(axis=1, ddof=1)
            v_c = sample_c.var(axis=1, ddof=1)
            se = np.sqrt(v_t / n_t + v_c / n_c)
            rejects += int(np.sum(np.abs((m_t - m_c) / np.maximum(se, 1e-18)) > z_crit))
            done += r
    else:
        raise ValueError("metric must be 'proportion' or 'mean'")
    return rejects / reps
