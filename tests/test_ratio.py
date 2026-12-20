"""Tests for delta-method ratio metric inference."""

from __future__ import annotations

import numpy as np
import pytest

from experimentkit import ratio, stats


def _ratio_data(rng, n, ratio_true=0.5, lam=3.0, lift=1.0):
    x = 1 + rng.poisson(lam, size=n)
    y = rng.poisson(ratio_true * lift * x)
    return y.astype(float), x.astype(float)


def test_ratio_estimate_and_formula_matches_manual():
    rng = np.random.default_rng(0)
    y, x = _ratio_data(rng, 500)
    res = ratio.delta_method_ratio(y, x, alpha=0.05)
    r_hat = y.mean() / x.mean()
    sx2 = np.var(x, ddof=1)
    sy2 = np.var(y, ddof=1)
    sxy = np.cov(y, x, ddof=1)[0, 1]
    n = len(y)
    var = (sy2 + r_hat**2 * sx2 - 2 * r_hat * sxy) / (n * x.mean() ** 2)
    assert res.estimate == pytest.approx(r_hat)
    assert res.variance == pytest.approx(var)
    assert res.se == pytest.approx(np.sqrt(var))
    assert res.ci_lower < res.estimate < res.ci_upper


def test_linearization_equivalent_to_delta_formula():
    rng = np.random.default_rng(1)
    y, x = _ratio_data(rng, 400)
    res = ratio.delta_method_ratio(y, x)
    z = (y - res.estimate * x) / x.mean()
    lin_var = np.var(z, ddof=1) / len(y)
    assert res.variance == pytest.approx(lin_var, rel=1e-10)
    assert res.linearized_se == pytest.approx(res.se, rel=1e-10)


def test_delta_method_matches_bootstrap_and_coverage():
    rng = np.random.default_rng(2)
    alpha = 0.05
    true_ratio = 0.5
    # Bootstrap (paired unit resampling) SE matches delta-method SE.
    y, x = _ratio_data(rng, 5000, ratio_true=true_ratio)
    res = ratio.delta_method_ratio(y, x)
    boot = stats.bootstrap_ci(
        lambda yy, xx: float(yy.sum() / xx.sum()),
        (y, x),
        reps=400,
        seed=9,
        paired=True,
    )
    assert abs(boot.se - res.se) / res.se < 0.15
    # CI coverage for the population ratio E[Y]/E[X] = true_ratio.
    covered = 0
    reps = 200
    for _ in range(reps):
        yr, xr = _ratio_data(rng, 800, ratio_true=true_ratio)
        rr = ratio.delta_method_ratio(yr, xr, alpha=alpha)
        covered += rr.ci_lower <= true_ratio <= rr.ci_upper
    assert 0.90 <= covered / reps <= 0.99


def test_ratio_ab_test_direction_and_null_calibration():
    rng = np.random.default_rng(3)
    y_t, x_t = _ratio_data(rng, 3000, lift=1.1)
    y_c, x_c = _ratio_data(rng, 3000, lift=1.0)
    ab = ratio.ratio_ab_test(y_t, x_t, y_c, x_c)
    assert ab.diff > 0
    assert ab.relative_lift == pytest.approx(
        ab.estimate_treatment / ab.estimate_control - 1
    )
    assert ab.p_value < 0.01
    assert ab.ci_lower > 0
    assert ab.relative_lift_ci_lower > 0
    # Null false-positive rate near alpha over a modest number of simulations.
    rejects = 0
    for _ in range(200):
        yt, xt = _ratio_data(rng, 800, lift=1.0)
        yc, xc = _ratio_data(rng, 800, lift=1.0)
        if ratio.ratio_ab_test(yt, xt, yc, xc).p_value < 0.05:
            rejects += 1
    assert 0.015 <= rejects / 200 <= 0.09


def test_edge_cases_and_validation():
    # Constant positive denominator is valid: reduces to mean(y)/c.
    y = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.full(4, 2.0)
    res = ratio.delta_method_ratio(y, x)
    assert res.estimate == pytest.approx(y.mean() / 2.0)
    assert res.se == pytest.approx(np.std(y, ddof=1) / np.sqrt(4) / 2.0)
    # Small-n warning.
    small = ratio.delta_method_ratio([1.0, 2.0, 3.0], [1.0, 1.0, 2.0])
    assert small.warning is not None
    with pytest.raises(ValueError):
        ratio.delta_method_ratio([1.0, 2.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        ratio.delta_method_ratio([1.0], [1.0])
    with pytest.raises(ValueError):
        ratio.delta_method_ratio([1.0, 2.0], [-1.0, 2.0])
    with pytest.raises(ValueError):
        ratio.delta_method_ratio([1.0, 2.0], [1.0, 2.0], alpha=1.5)


def test_ratio_ab_to_dict():
    rng = np.random.default_rng(4)
    y_t, x_t = _ratio_data(rng, 100)
    y_c, x_c = _ratio_data(rng, 100)
    d = ratio.ratio_ab_test(y_t, x_t, y_c, x_c).to_dict()
    assert isinstance(d["diff"], float)
    assert isinstance(d["treatment"]["estimate"], float)
