"""Tests for CUPED variance reduction."""

from __future__ import annotations

import numpy as np
import pytest

from experimentkit import cuped


def test_theta_recovers_true_coefficient():
    rng = np.random.default_rng(0)
    n = 5000
    x = rng.normal(2.0, 1.5, size=n)
    eps = rng.normal(0, 1, size=n)
    y = 3.0 + 0.8 * x + eps
    theta = cuped.cuped_theta(x, y)
    assert theta == pytest.approx(0.8, abs=0.03)
    assert theta == pytest.approx(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))


def test_cuped_adjust_formula_and_mean_preservation():
    rng = np.random.default_rng(1)
    x = rng.normal(size=1000)
    y = 2 * x + rng.normal(size=1000)
    theta = cuped.cuped_theta(x, y)
    adj = cuped.cuped_adjust(y, x, theta=theta)
    expected = y - theta * (x - x.mean())
    assert np.allclose(adj, expected)
    assert adj.mean() == pytest.approx(y.mean(), abs=1e-10)


def test_variance_reduction_matches_one_minus_rho_squared():
    rng = np.random.default_rng(2)
    n = 20000
    for rho in (0.3, 0.6, 0.8):
        x = rng.normal(0, 1, size=n)
        eps = rng.normal(0, 1, size=n)
        y = rho * x + np.sqrt(1 - rho**2) * eps
        adj = cuped.cuped_adjust(y, x)
        var_red = 1 - np.var(adj, ddof=1) / np.var(y, ddof=1)
        assert var_red == pytest.approx(rho**2, abs=0.02)
        assert cuped.variance_reduction_theoretical(x, y) == pytest.approx(rho**2, abs=0.02)


def test_cuped_test_unbiased_and_coverage():
    rng = np.random.default_rng(3)
    reps = 600
    n = 400
    alpha = 0.05
    true_tau = 0.25
    effects = []
    covered_raw = 0
    covered_adj = 0
    vr_raw_sum = 0.0
    vr_adj_sum = 0.0
    for _ in range(reps):
        tr = rng.integers(0, 2, size=n).astype(bool)
        x = rng.normal(0, 1, size=n)
        y = 1.0 + true_tau * tr + 0.7 * x + rng.normal(0, np.sqrt(1 - 0.7**2), size=n)
        res = cuped.cuped_test(tr, y, x, alpha=alpha)
        effects.append(res.adjusted_effect)
        covered_raw += res.raw_ci_lower <= true_tau <= res.raw_ci_upper
        covered_adj += res.adjusted_ci_lower <= true_tau <= res.adjusted_ci_upper
        vr_raw_sum += res.raw_se**2
        vr_adj_sum += res.adjusted_se**2
    assert np.mean(effects) == pytest.approx(true_tau, abs=0.03)
    assert abs(np.mean(effects) - true_tau) <= 3 * np.std(effects, ddof=1) / np.sqrt(reps)
    # CI coverage approximately nominal.
    assert 0.92 <= covered_raw / reps <= 0.98
    assert 0.92 <= covered_adj / reps <= 0.98
    # CUPED shrinks the squared SE materially (approaching 1 - rho^2).
    assert vr_adj_sum < 0.65 * vr_raw_sum


def test_theta_source_control_and_fixed_theta():
    rng = np.random.default_rng(4)
    tr = rng.integers(0, 2, size=1000).astype(bool)
    x = rng.normal(size=1000)
    y = 0.5 * tr + 1.2 * x + rng.normal(scale=0.5, size=1000)
    pooled = cuped.cuped_test(tr, y, x, theta_source="pooled")
    control = cuped.cuped_test(tr, y, x, theta_source="control")
    fixed = cuped.cuped_test(tr, y, x, theta=1.2)
    assert control.theta == pytest.approx(
        cuped.cuped_theta(x[~tr], y[~tr])
    )
    assert fixed.theta == 1.2 and fixed.theta_source == "fixed"
    assert pooled.theta == pytest.approx(cuped.cuped_theta(x, y))
    # All estimate the same treatment effect within noise.
    assert abs(pooled.adjusted_effect - 0.5) < 0.5
    assert abs(control.adjusted_effect - 0.5) < 0.5


def test_cuped_result_to_dict_and_validation():
    rng = np.random.default_rng(5)
    tr = rng.integers(0, 2, size=200)
    x = rng.normal(size=200)
    y = x + rng.normal(size=200)
    res = cuped.cuped_test(tr, y, x)
    d = res.to_dict()
    assert isinstance(d["theta"], float)
    assert "adjusted_effect" in d
    with pytest.raises(ValueError):
        cuped.cuped_test([0, 1, 2], [1, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError):
        cuped.cuped_test([1, 1], [1, 2], [1, 2])
    with pytest.raises(ValueError):
        cuped.cuped_theta([1, 1, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        cuped.cuped_test([0, 1, 0, 1], [1, 2, 3, 4], [1, 2, 3, 4], theta_source="bad")
