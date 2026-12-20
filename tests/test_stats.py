"""Tests for shared two-arm statistical helpers."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps
from statsmodels.stats.proportion import proportions_ztest

from experimentkit import stats


def test_two_proportion_test_matches_statsmodels_ztest():
    x_t, n_t, x_c, n_c = 120, 1000, 100, 1000
    res = stats.two_proportion_test(x_t, n_t, x_c, n_c)
    z_sm, p_sm = proportions_ztest(
        np.array([x_t, x_c]), np.array([n_t, n_c]), alternative="two-sided"
    )
    assert res.z_stat == pytest.approx(z_sm, abs=1e-12)
    assert res.p_value == pytest.approx(p_sm, abs=1e-12)
    assert res.diff == pytest.approx(0.02)
    assert res.diff_pp == pytest.approx(2.0)
    assert res.relative_lift == pytest.approx(0.2)


def test_two_proportion_test_ci_contains_diff_and_matches_manual():
    res = stats.two_proportion_test(50, 500, 40, 500, alpha=0.05)
    p_t, p_c = 0.1, 0.08
    se = np.sqrt(p_t * (1 - p_t) / 500 + p_c * (1 - p_c) / 500)
    z = sps.norm.ppf(0.975)
    assert res.se_unpooled == pytest.approx(se)
    assert res.ci_lower == pytest.approx(0.02 - z * se)
    assert res.ci_upper == pytest.approx(0.02 + z * se)
    assert res.newcombe_ci_lower < res.diff < res.newcombe_ci_upper
    assert res.ci_lower < res.diff < res.ci_upper


def test_two_proportion_test_alternative_directions():
    greater = stats.two_proportion_test(120, 1000, 100, 1000, alternative="greater")
    less = stats.two_proportion_test(120, 1000, 100, 1000, alternative="less")
    assert greater.p_value < 0.10
    assert less.p_value > 0.90
    assert greater.p_value + less.p_value == pytest.approx(1.0)


def test_two_sample_mean_test_matches_scipy_welch():
    rng = np.random.default_rng(0)
    y_t = rng.normal(0.3, 1.2, size=200)
    y_c = rng.normal(0.0, 1.0, size=180)
    res = stats.two_sample_mean_test(y_t, y_c)
    ref = sps.ttest_ind(y_t, y_c, equal_var=False)
    assert res.t_stat == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.diff == pytest.approx(y_t.mean() - y_c.mean())
    assert res.ci_lower < res.diff < res.ci_upper
    # Welch df is non-integer in general.
    assert 150 < res.df < 380


def test_two_sample_mean_test_equal_var_and_mannwhitney():
    rng = np.random.default_rng(1)
    y_t = rng.normal(1.0, 1.0, size=120)
    y_c = rng.normal(0.0, 1.0, size=120)
    res = stats.two_sample_mean_test(y_t, y_c, equal_var=True, mannwhitney=True)
    ref = sps.ttest_ind(y_t, y_c, equal_var=True)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.mannwhitney_p_value is not None and res.mannwhitney_p_value < 0.01
    assert res.hodges_lehmann_estimate is not None
    assert res.hodges_lehmann_estimate == pytest.approx(1.0, abs=0.25)
    assert res.mannwhitney_ci_lower < res.hodges_lehmann_estimate < res.mannwhitney_ci_upper


def test_bootstrap_ci_single_sample_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(5.0, 1.0, size=300)
    res = stats.bootstrap_ci(np.mean, x, reps=400, seed=123)
    assert res.estimate == pytest.approx(5.0, abs=0.2)
    assert res.ci_lower < res.estimate < res.ci_upper
    assert res.reps == 400 and res.seed == 123
    # Deterministic for fixed seed.
    res2 = stats.bootstrap_ci(np.mean, x, reps=400, seed=123)
    assert res.ci_lower == res2.ci_lower and res.ci_upper == res2.ci_upper


def test_bootstrap_ci_two_samples_difference():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 1.0, size=150)
    b = rng.normal(0.0, 1.0, size=150)
    res = stats.bootstrap_ci(lambda u, v: float(np.mean(u) - np.mean(v)), (a, b), reps=300, seed=5)
    assert res.estimate == pytest.approx(a.mean() - b.mean())
    assert res.ci_lower < res.estimate < res.ci_upper
    assert res.ci_lower > 0.5


def test_to_dict_json_serialisable():
    res = stats.two_proportion_test(10, 100, 5, 100)
    d = res.to_dict()
    assert isinstance(d["z_stat"], float)
    assert isinstance(d["n_treatment"], int)
    import json

    json.dumps(d)
