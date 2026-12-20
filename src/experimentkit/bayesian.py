"""Bayesian readouts for binary and continuous A/B tests.

Binary metric (Beta–Binomial)
-----------------------------
With a ``Beta(a, b)`` prior and ``s`` successes in ``n`` trials the posterior is
``p | data ~ Beta(a + s, b + n − s)``.  For independent posteriors
``p_t ~ Beta(a_t, b_t)`` and ``p_c ~ Beta(a_c, b_c)``:

- ``P(p_t > p_c) = ∫_0^1 f_t(x) F_c(x) dx`` (computed by adaptive quadrature
  to ~1e-10; cross-checked against Monte Carlo in tests).
- Expected loss of choosing treatment is
  ``EL_treat = E[max(p_c − p_t, 0)]`` and of choosing control is
  ``EL_control = E[max(p_t − p_c, 0)]``, computed from one-dimensional Beta
  integrals; ``EL_treat < EL_control`` favours treatment.
- Credible intervals for the absolute difference ``p_t − p_c`` and relative
  lift ``(p_t − p_c) / p_c`` are equal-tailed quantiles from fixed-seed
  posterior draws (Monte Carlo with ``n_draws``).

Continuous metric (Normal–Normal / Student-t)
---------------------------------------------
Treating the arm sample means as normal with known sampling variance
``s² / n`` (estimated from the sample; a normal approximation to the Bayesian
t-test with flat prior), and a ``N(μ_0, τ_0²)`` prior on each arm mean, the
posterior is

``μ_a | data ~ N( (μ_0/τ_0² + n x̄ / s²) / (1/τ_0² + n/s²), 1/(1/τ_0² + n/s²) )``.

With ``prior_sd=None`` a flat prior is used, giving
``μ_a | data ~ N(x̄, s²/n)``.  The difference ``D = μ_t − μ_c`` is normal with
mean ``d`` and variance ``v_t + v_c``, so ``P(μ_t > μ_c) = Φ(d / √v)``, and
``E[max(−D, 0)] = √v φ(d/√v) − d Φ(−d/√v)`` (exact normal expected loss).

References
----------
Stucchio, C. (2015). Bayesian A/B testing. *Technical report*.
Kohavi, Tang & Xu (2020). *Trustworthy Online Controlled Experiments*.
Gelman, Carlin, Stern & Rubin (2013). *Bayesian Data Analysis* (3rd ed.).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import integrate, special, stats

from ._base import BaseResult

__all__ = [
    "BayesianBinaryResult",
    "BayesianNormalResult",
    "RecommendationResult",
    "bayes_binary",
    "bayes_normal",
    "bayes_normal_from_summary",
    "recommend",
]


@dataclass
class BayesianBinaryResult(BaseResult):
    """Posterior readout for a binary metric with Beta priors."""

    posterior_a_treatment: float
    posterior_b_treatment: float
    posterior_a_control: float
    posterior_b_control: float
    posterior_mean_treatment: float
    posterior_mean_control: float
    posterior_sd_treatment: float
    posterior_sd_control: float
    probability_treat_better: float
    expected_loss_treatment: float
    expected_loss_control: float
    diff_mean: float
    diff_ci_lower: float
    diff_ci_upper: float
    relative_lift_mean: float
    relative_lift_ci_lower: float
    relative_lift_ci_upper: float
    alpha: float
    prior_a: float
    prior_b: float
    n_draws: int
    seed: int
    probability_better: float
    expected_loss: float
    ci_lower: float
    ci_upper: float
    recommendation: str


def _p_beta_greater(a1: float, b1: float, a2: float, b2: float) -> float:
    """Exact-ish ``P(X > Y)`` for independent ``X~Beta(a1,b1)``, ``Y~Beta(a2,b2)``.

    Computes ``∫_0^1 f_X(x) F_Y(x) dx`` with adaptive Gauss–Kronrod quadrature;
    split near both ends helps when parameters are extreme.
    """
    def integrand(x: float) -> float:
        return float(stats.beta.pdf(x, a1, b1) * stats.beta.cdf(x, a2, b2))

    pts = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    val, _err = integrate.quad(
        integrand, 0.0, 1.0, points=pts, epsabs=1e-11, epsrel=1e-9, limit=400
    )
    return float(min(max(val, 0.0), 1.0))


def _expected_loss_beta(
    a_lose: float, b_lose: float, a_win: float, b_win: float
) -> float:
    """``E[max(lose − win, 0)]`` for independent Beta random variables.

    Uses ``E[(Y − X)+] = ∫_0^1 f_Y(y) [y F_X(y) − E[X 1{X ≤ y}]] dy`` where
    ``E[X 1{X ≤ y}] = E[X] · I_y(a_X + 1, b_X)`` and ``I_y`` is the regularised
    incomplete beta function.  Here ``X = win``, ``Y = lose``.
    """
    mean_win = a_win / (a_win + b_win)

    def integrand(y: float) -> float:
        fy = float(stats.beta.pdf(y, a_lose, b_lose))
        term = y * float(special.betainc(a_win, b_win, y)) - mean_win * float(
            special.betainc(a_win + 1.0, b_win, y)
        )
        return fy * term

    pts = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    val, _err = integrate.quad(
        integrand, 0.0, 1.0, points=pts, epsabs=1e-11, epsrel=1e-9, limit=400
    )
    return float(max(val, 0.0))


def bayes_binary(
    successes_t: int,
    trials_t: int,
    successes_c: int,
    trials_c: int,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
    alpha: float = 0.05,
    n_draws: int = 200_000,
    seed: int = 42,
) -> BayesianBinaryResult:
    """Beta–Binomial posterior readout for a binary conversion metric.

    Parameters
    ----------
    successes_t, trials_t, successes_c, trials_c : int
        Success counts and sample sizes per arm.
    prior_a, prior_b : float, default 1.0
        Beta prior hyperparameters (default ``Beta(1, 1)`` uniform; use
        ``0.5, 0.5`` for Jeffreys).
    alpha : float, default 0.05
        Credible intervals have level ``1 − alpha``.
    n_draws : int, default 200_000
        Posterior draws used for equal-tailed CrIs of diff and relative lift.
    seed : int, default 42
        Fixed seed for deterministic Monte Carlo credible intervals.

    Returns
    -------
    BayesianBinaryResult
        Posterior parameters/means/SDs, exact ``P(p_t > p_c)``, expected losses
        for choosing each arm, equal-tailed CrIs for absolute diff and relative
        lift, and a plain-language recommendation.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if prior_a <= 0 or prior_b <= 0:
        raise ValueError("Beta prior parameters must be positive")
    for name, s, n in (("treatment", successes_t, trials_t), ("control", successes_c, trials_c)):
        if n <= 0:
            raise ValueError(f"{name} trials must be positive")
        if not 0 <= s <= n:
            raise ValueError(f"{name} successes must satisfy 0 <= s <= n")
    if n_draws < 1000:
        raise ValueError("n_draws must be at least 1000")
    s_t, n_t = int(successes_t), int(trials_t)
    s_c, n_c = int(successes_c), int(trials_c)

    a_t, b_t = float(prior_a + s_t), float(prior_b + n_t - s_t)
    a_c, b_c = float(prior_a + s_c), float(prior_b + n_c - s_c)
    mean_t, mean_c = a_t / (a_t + b_t), a_c / (a_c + b_c)
    sd_t = float(np.sqrt(a_t * b_t / ((a_t + b_t) ** 2 * (a_t + b_t + 1))))
    sd_c = float(np.sqrt(a_c * b_c / ((a_c + b_c) ** 2 * (a_c + b_c + 1))))

    prob_better = _p_beta_greater(a_t, b_t, a_c, b_c)
    el_treat = _expected_loss_beta(a_c, b_c, a_t, b_t)  # E[max(p_c − p_t, 0)]
    el_control = _expected_loss_beta(a_t, b_t, a_c, b_c)  # E[max(p_t − p_c, 0)]

    rng = np.random.default_rng(seed)
    draws_t = rng.beta(a_t, b_t, size=n_draws)
    draws_c = rng.beta(a_c, b_c, size=n_draws)
    diff = draws_t - draws_c
    rel = (draws_t - draws_c) / draws_c
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    diff_lo, diff_hi = np.quantile(diff, [lo_q, hi_q])
    rel_lo, rel_hi = np.quantile(rel, [lo_q, hi_q])
    diff_mean = float(diff.mean())
    rel_mean = float(rel.mean())

    decision = (
        "ship_treatment"
        if prob_better >= 1 - alpha and el_treat < el_control
        else "keep_control"
    )

    return BayesianBinaryResult(
        posterior_a_treatment=a_t,
        posterior_b_treatment=b_t,
        posterior_a_control=a_c,
        posterior_b_control=b_c,
        posterior_mean_treatment=float(mean_t),
        posterior_mean_control=float(mean_c),
        posterior_sd_treatment=sd_t,
        posterior_sd_control=sd_c,
        probability_treat_better=prob_better,
        expected_loss_treatment=float(el_treat),
        expected_loss_control=float(el_control),
        diff_mean=diff_mean,
        diff_ci_lower=float(diff_lo),
        diff_ci_upper=float(diff_hi),
        relative_lift_mean=rel_mean,
        relative_lift_ci_lower=float(rel_lo),
        relative_lift_ci_upper=float(rel_hi),
        alpha=float(alpha),
        prior_a=float(prior_a),
        prior_b=float(prior_b),
        n_draws=int(n_draws),
        seed=int(seed),
        probability_better=prob_better,
        expected_loss=float(el_treat),
        ci_lower=float(diff_lo),
        ci_upper=float(diff_hi),
        recommendation=decision,
    )


@dataclass
class BayesianNormalResult(BaseResult):
    """Posterior readout for a continuous mean metric (Normal–Normal)."""

    n_treatment: int
    n_control: int
    mean_treatment: float
    mean_control: float
    sd_treatment: float
    sd_control: float
    posterior_mean_treatment: float
    posterior_sd_treatment: float
    posterior_mean_control: float
    posterior_sd_control: float
    diff_mean: float
    diff_sd: float
    probability_treat_better: float
    expected_loss_treatment: float
    expected_loss_control: float
    ci_lower: float
    ci_upper: float
    relative_lift_mean: float
    relative_lift_ci_lower: float
    relative_lift_ci_upper: float
    alpha: float
    prior_mu: float
    prior_sd: float | None
    n_draws: int
    seed: int
    probability_better: float
    expected_loss: float
    recommendation: str


def _normal_expected_loss(diff_mean: float, diff_sd: float) -> tuple[float, float]:
    """Return ``(E[max(-D,0)], E[max(D,0)])`` for ``D ~ N(diff_mean, diff_sd²)``."""
    if diff_sd <= 0:
        return max(-diff_mean, 0.0), max(diff_mean, 0.0)
    z = diff_mean / diff_sd
    phi = float(stats.norm.pdf(z))
    cdf = float(stats.norm.cdf(z))
    loss_treat = float(diff_sd * phi - diff_mean * (1 - cdf))
    loss_control = float(diff_sd * phi + diff_mean * cdf)
    return max(loss_treat, 0.0), max(loss_control, 0.0)


def bayes_normal_from_summary(
    mean_t: float,
    sd_t: float,
    n_t: int,
    mean_c: float,
    sd_c: float,
    n_c: int,
    prior_mu: float = 0.0,
    prior_sd: float | None = None,
    alpha: float = 0.05,
    n_draws: int = 200_000,
    seed: int = 42,
) -> BayesianNormalResult:
    """Normal–Normal posterior readout from arm summary statistics.

    See module docstring for formulas.  ``prior_sd=None`` uses a flat prior
    (posterior mean = sample mean, posterior variance = ``s²/n``); otherwise a
    ``N(prior_mu, prior_sd²)`` prior is combined with the normal likelihood
    using the sample variance as the known sampling variance.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_t < 2 or n_c < 2:
        raise ValueError("each arm needs at least two observations")
    if sd_t < 0 or sd_c < 0:
        raise ValueError("standard deviations must be non-negative")
    if not np.all(np.isfinite([mean_t, mean_c, sd_t, sd_c])):
        raise ValueError("summary statistics must be finite")
    if prior_sd is not None and prior_sd <= 0:
        raise ValueError("prior_sd must be positive or None")
    if n_draws < 1000:
        raise ValueError("n_draws must be at least 1000")

    def posterior(mean: float, sd: float, n: int) -> tuple[float, float]:
        if prior_sd is None or sd == 0.0:
            # Flat prior, or zero sampling variance: posterior concentrates at
            # the observed mean with zero variance (likelihood dominates prior).
            return float(mean), (0.0 if sd == 0.0 else float(sd**2 / n))
        prior_prec = 1.0 / prior_sd**2
        data_prec = n / sd**2
        prec = prior_prec + data_prec
        post_var = 1.0 / prec
        post_mean = post_var * (prior_mu * prior_prec + n * mean / sd**2)
        return float(post_mean), float(post_var)

    post_mean_t, post_var_t = posterior(float(mean_t), float(sd_t), int(n_t))
    post_mean_c, post_var_c = posterior(float(mean_c), float(sd_c), int(n_c))
    post_sd_t, post_sd_c = float(np.sqrt(max(post_var_t, 0.0))), float(
        np.sqrt(max(post_var_c, 0.0))
    )
    diff_mean = post_mean_t - post_mean_c
    diff_var = post_var_t + post_var_c
    diff_sd = float(np.sqrt(max(diff_var, 0.0)))

    if diff_sd > 0:
        prob_better = float(stats.norm.cdf(diff_mean / diff_sd))
        z_crit = float(stats.norm.ppf(1 - alpha / 2))
        ci_lo, ci_hi = diff_mean - z_crit * diff_sd, diff_mean + z_crit * diff_sd
    else:
        prob_better = 1.0 if diff_mean > 0 else (0.0 if diff_mean < 0 else 0.5)
        ci_lo = ci_hi = diff_mean
    el_treat, el_control = _normal_expected_loss(diff_mean, diff_sd)

    rng = np.random.default_rng(seed)
    draws_t = rng.normal(post_mean_t, post_sd_t, size=n_draws) if post_sd_t > 0 else np.full(
        n_draws, post_mean_t
    )
    draws_c = rng.normal(post_mean_c, post_sd_c, size=n_draws) if post_sd_c > 0 else np.full(
        n_draws, post_mean_c
    )
    rel = (draws_t - draws_c) / np.where(draws_c != 0, draws_c, np.nan)
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    if np.all(np.isfinite(rel)):
        rel_lo, rel_hi = np.quantile(rel, [lo_q, hi_q])
        rel_mean = float(np.mean(rel))
    else:
        rel_mean = rel_lo = rel_hi = float("nan")

    decision = (
        "ship_treatment"
        if prob_better >= 1 - alpha and el_treat < el_control
        else "keep_control"
    )
    return BayesianNormalResult(
        n_treatment=int(n_t),
        n_control=int(n_c),
        mean_treatment=float(mean_t),
        mean_control=float(mean_c),
        sd_treatment=float(sd_t),
        sd_control=float(sd_c),
        posterior_mean_treatment=post_mean_t,
        posterior_sd_treatment=post_sd_t,
        posterior_mean_control=post_mean_c,
        posterior_sd_control=post_sd_c,
        diff_mean=float(diff_mean),
        diff_sd=diff_sd,
        probability_treat_better=prob_better,
        expected_loss_treatment=float(el_treat),
        expected_loss_control=float(el_control),
        ci_lower=float(ci_lo),
        ci_upper=float(ci_hi),
        relative_lift_mean=float(rel_mean),
        relative_lift_ci_lower=float(rel_lo),
        relative_lift_ci_upper=float(rel_hi),
        alpha=float(alpha),
        prior_mu=float(prior_mu),
        prior_sd=None if prior_sd is None else float(prior_sd),
        n_draws=int(n_draws),
        seed=int(seed),
        probability_better=prob_better,
        expected_loss=float(el_treat),
        recommendation=decision,
    )


def bayes_normal(
    y_t: Sequence[float] | np.ndarray,
    y_c: Sequence[float] | np.ndarray,
    prior_mu: float = 0.0,
    prior_sd: float | None = None,
    alpha: float = 0.05,
    n_draws: int = 200_000,
    seed: int = 42,
) -> BayesianNormalResult:
    """Normal–Normal Bayesian readout from continuous arm samples."""
    arr_t = np.asarray(y_t, dtype=float).ravel()
    arr_c = np.asarray(y_c, dtype=float).ravel()
    if arr_t.size < 2 or arr_c.size < 2:
        raise ValueError("each arm needs at least two observations")
    if not (np.all(np.isfinite(arr_t)) and np.all(np.isfinite(arr_c))):
        raise ValueError("observations must be finite")
    return bayes_normal_from_summary(
        mean_t=float(arr_t.mean()),
        sd_t=float(arr_t.std(ddof=1)),
        n_t=arr_t.size,
        mean_c=float(arr_c.mean()),
        sd_c=float(arr_c.std(ddof=1)),
        n_c=arr_c.size,
        prior_mu=prior_mu,
        prior_sd=prior_sd,
        alpha=alpha,
        n_draws=n_draws,
        seed=seed,
    )


@dataclass
class RecommendationResult(BaseResult):
    """Simple Bayesian decision-rule output."""

    decision: str
    probability: float
    expected_loss: float
    threshold: float
    max_expected_loss: float | None
    reason: str


def recommend(
    ship_prob: float,
    expected_loss: float,
    threshold: float = 0.95,
    max_expected_loss: float | None = None,
) -> RecommendationResult:
    """Recommend ship vs hold from posterior probability and expected loss.

    Parameters
    ----------
    ship_prob : float
        Posterior probability ``P(treatment > control)`` (or expected lift > 0).
    expected_loss : float
        Expected loss from choosing treatment (probability units or metric
        units, matching ``max_expected_loss``).
    threshold : float, default 0.95
        Minimum posterior probability required to ship.
    max_expected_loss : float, optional
        Optional cap on acceptable expected loss.

    Returns
    -------
    RecommendationResult
        ``decision`` is ``'ship_treatment'`` when ``ship_prob >= threshold`` and
        expected loss is within the optional cap; otherwise ``'keep_control'``.
    """
    if not 0 <= ship_prob <= 1:
        raise ValueError("ship_prob must be in [0, 1]")
    if expected_loss < 0:
        raise ValueError("expected_loss must be non-negative")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    if max_expected_loss is not None and max_expected_loss < 0:
        raise ValueError("max_expected_loss must be non-negative")
    prob_ok = ship_prob >= threshold
    loss_ok = max_expected_loss is None or expected_loss <= max_expected_loss
    if prob_ok and loss_ok:
        decision = "ship_treatment"
        reason = (
            f"P(treat > control)={ship_prob:.3f} >= {threshold:.2f} and expected loss="
            f"{expected_loss:.5g} within acceptable bound."
        )
    elif not prob_ok:
        decision = "keep_control"
        reason = f"P(treat > control)={ship_prob:.3f} < required {threshold:.2f}."
    else:
        decision = "keep_control"
        reason = (
            f"Expected loss {expected_loss:.5g} exceeds cap {max_expected_loss:.5g}."
        )
    return RecommendationResult(
        decision=decision,
        probability=float(ship_prob),
        expected_loss=float(expected_loss),
        threshold=float(threshold),
        max_expected_loss=None if max_expected_loss is None else float(max_expected_loss),
        reason=reason,
    )
