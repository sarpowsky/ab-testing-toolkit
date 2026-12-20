"""CUPED variance reduction using pre-experiment covariates.

CUPED (Controlled-experiment Using Pre-Experiment Data; Deng, Xu, Kohavi &
Walker, WSDM 2013) uses a covariate ``X`` measured before randomisation and
correlated with the outcome ``Y`` to remove predictable variance without
biasing the treatment effect:

.. math::

    \\hat\\theta = \\frac{\\mathrm{Cov}(X, Y)}{\\mathrm{Var}(X)}, \\qquad
    Y^{\\mathrm{cuped}} = Y - \\hat\\theta (X - \\bar X)

Because ``X`` is pre-treatment and randomisation balances its distribution
across arms in expectation, ``E[Y_cuped | T=1] − E[Y_cuped | T=0]`` is an
unbiased estimator of the average treatment effect.  For a linear relationship
the asymptotic variance reduction is ``1 − ρ²`` where
``ρ = Corr(X, Y)``.

Assumptions
-----------
- ``X`` is measured before treatment assignment (or is otherwise unaffected by
  treatment).
- ``Var(X) > 0``.
- Treatment assignment is randomised (or unconfounded) so the covariate mean
  ``E[X]`` is common across arms.

The point-estimate ``theta`` is optionally estimated with ``theta_source``:

- ``'pooled'`` (default): both arms pooled.  Valid because a pre-treatment
  covariate is independent of assignment; mixed with the treatment shift in Y
  the pooled covariance estimator remains consistent for ``Cov(X, Y(0))``.
- ``'control'``: control arm only, avoiding any treatment-effect contribution
  to the covariance estimate (slightly noisier but strictly outcome-baseline).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._base import BaseResult
from .stats import MeanTestResult, two_sample_mean_test

__all__ = [
    "CUPEDResult",
    "cuped_theta",
    "cuped_adjust",
    "cuped_test",
    "variance_reduction_theoretical",
]


def _as_arrays(*arrays: Sequence[float] | np.ndarray) -> list[np.ndarray]:
    out = [np.asarray(a, dtype=float).ravel() for a in arrays]
    return out


def cuped_theta(
    covariate: Sequence[float] | np.ndarray,
    outcome: Sequence[float] | np.ndarray,
) -> float:
    """Estimate the CUPED coefficient ``θ = Cov(X, Y) / Var(X)``.

    Uses sample covariance and variance with ``ddof=1``.  Raises ``ValueError``
    if the covariate has zero variance or inputs differ in length.
    """
    x, y = _as_arrays(covariate, outcome)
    if x.size != y.size:
        raise ValueError("covariate and outcome must have the same length")
    if x.size < 2:
        raise ValueError("need at least two observations")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("inputs must be finite")
    var_x = float(np.var(x, ddof=1))
    if var_x <= 0:
        raise ValueError("covariate variance must be positive")
    cov_xy = float(np.cov(x, y, ddof=1)[0, 1])
    return float(cov_xy / var_x)


def cuped_adjust(
    outcome: Sequence[float] | np.ndarray,
    covariate: Sequence[float] | np.ndarray,
    theta: float | None = None,
) -> np.ndarray:
    """Return CUPED-adjusted outcomes ``Y_adj = Y − θ (X − X̄)``.

    Parameters
    ----------
    outcome, covariate : array-like
        Outcome ``Y`` and pre-experiment covariate ``X`` (same length).
    theta : float, optional
        Pre-computed coefficient.  If None, estimated from the supplied arrays
        with :func:`cuped_theta` (pooled sample ``Cov(X,Y)/Var(X)``).

    Returns
    -------
    numpy.ndarray
        Adjusted outcomes of the same shape as ``outcome``.
    """
    y = np.asarray(outcome, dtype=float)
    x = np.asarray(covariate, dtype=float)
    if y.shape != x.shape:
        raise ValueError("outcome and covariate must have the same shape")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("inputs must be finite")
    if theta is None:
        theta = cuped_theta(x, y)
    theta = float(theta)
    return y - theta * (x - np.mean(x))


def variance_reduction_theoretical(
    covariate: Sequence[float] | np.ndarray,
    outcome: Sequence[float] | np.ndarray,
) -> float:
    """Theoretical asymptotic variance reduction ``ρ²`` (as a fraction).

    Returns ``Corr(X, Y)²`` estimated from the supplied arrays.
    """
    x, y = _as_arrays(covariate, outcome)
    if x.size != y.size or x.size < 2:
        raise ValueError("inputs must have equal length >= 2")
    if np.std(x, ddof=1) == 0 or np.std(y, ddof=1) == 0:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return float(r * r)


@dataclass
class CUPEDResult(BaseResult):
    """Result of a two-arm CUPED analysis.

    ``variance_reduction_pct`` is ``100 * (1 − Var(Y_adj) / Var(Y))`` on the
    pooled sample, which is approximately ``100 * ρ²``.  Effects are
    treatment − control.
    """

    n_treatment: int
    n_control: int
    theta: float
    theta_source: str
    covariate_mean: float
    covariate_corr: float
    theoretical_variance_reduction_pct: float
    variance_reduction_pct: float
    raw_effect: float
    raw_se: float
    raw_p_value: float
    raw_ci_lower: float
    raw_ci_upper: float
    adjusted_effect: float
    adjusted_se: float
    adjusted_p_value: float
    adjusted_ci_lower: float
    adjusted_ci_upper: float
    alpha: float
    raw_test: MeanTestResult
    adjusted_test: MeanTestResult


def cuped_test(
    treatment: Sequence[int | bool] | np.ndarray,
    outcome: Sequence[float] | np.ndarray,
    covariate: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    theta: float | None = None,
    theta_source: str = "pooled",
    covariate_mean: float | None = None,
    equal_var: bool = False,
) -> CUPEDResult:
    """Run a two-arm treatment-effect test with CUPED adjustment.

    Parameters
    ----------
    treatment : array-like of {0, 1} or bool
        Arm indicator: 1/True = treatment, 0/False = control.
    outcome : array-like
        Per-unit outcome ``Y``.
    covariate : array-like
        Pre-experiment covariate ``X`` aligned with units.
    alpha : float, default 0.05
        Confidence level is ``1 − alpha``.
    theta : float, optional
        Fixed adjustment coefficient.  If None, estimated from data according
        to ``theta_source``.
    theta_source : {'pooled', 'control'}, default 'pooled'
        Data used to estimate theta when ``theta`` is None.  ``'control'``
        uses only control units to avoid treatment-effect leakage.
    covariate_mean : float, optional
        Centring constant ``E[X]``.  Defaults to the pooled sample mean.
    equal_var : bool, default False
        Passed to the Welch/pooled t-test for both raw and adjusted outcomes.

    Returns
    -------
    CUPEDResult
        Theta, variance-reduction %, raw vs adjusted effect/SE/CI/p-value and
        the underlying :class:`~experimentkit.stats.MeanTestResult` objects.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if theta_source not in {"pooled", "control"}:
        raise ValueError("theta_source must be 'pooled' or 'control'")
    t_arr = np.asarray(treatment)
    if t_arr.dtype == bool:
        t_bool = t_arr
    else:
        t_arr = np.asarray(treatment, dtype=float)
        if not np.all(np.isin(t_arr, [0.0, 1.0])):
            raise ValueError("treatment must be binary 0/1 or boolean")
        t_bool = t_arr == 1.0
    y = np.asarray(outcome, dtype=float).ravel()
    x = np.asarray(covariate, dtype=float).ravel()
    if not (t_bool.ndim == 1 and y.ndim == 1 and x.ndim == 1):
        raise ValueError("treatment, outcome and covariate must be 1-D")
    if not (t_bool.size == y.size == x.size):
        raise ValueError("treatment, outcome and covariate must have equal length")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise ValueError("outcome and covariate must be finite")
    n_t = int(t_bool.sum())
    n_c = int((~t_bool).sum())
    if n_t < 2 or n_c < 2:
        raise ValueError("each arm needs at least two observations")

    if theta is None:
        if theta_source == "pooled":
            theta_hat = cuped_theta(x, y)
        else:
            theta_hat = cuped_theta(x[~t_bool], y[~t_bool])
    else:
        theta_hat = float(theta)
    x_mean = float(np.mean(x)) if covariate_mean is None else float(covariate_mean)
    y_adj = y - theta_hat * (x - x_mean)

    raw_test = two_sample_mean_test(y[t_bool], y[~t_bool], alpha=alpha, equal_var=equal_var)
    adj_test = two_sample_mean_test(
        y_adj[t_bool], y_adj[~t_bool], alpha=alpha, equal_var=equal_var
    )
    var_y = float(np.var(y, ddof=1))
    var_adj = float(np.var(y_adj, ddof=1))
    var_red = 100.0 * (1.0 - var_adj / var_y) if var_y > 0 else 0.0
    rho = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 0.0
    theo = 100.0 * rho * rho

    return CUPEDResult(
        n_treatment=n_t,
        n_control=n_c,
        theta=float(theta_hat),
        theta_source=theta_source if theta is None else "fixed",
        covariate_mean=x_mean,
        covariate_corr=float(rho),
        theoretical_variance_reduction_pct=float(theo),
        variance_reduction_pct=float(var_red),
        raw_effect=float(raw_test.diff),
        raw_se=float(raw_test.se),
        raw_p_value=float(raw_test.p_value),
        raw_ci_lower=float(raw_test.ci_lower),
        raw_ci_upper=float(raw_test.ci_upper),
        adjusted_effect=float(adj_test.diff),
        adjusted_se=float(adj_test.se),
        adjusted_p_value=float(adj_test.p_value),
        adjusted_ci_lower=float(adj_test.ci_lower),
        adjusted_ci_upper=float(adj_test.ci_upper),
        alpha=float(alpha),
        raw_test=raw_test,
        adjusted_test=adj_test,
    )
