"""Tests for the SRM chi-square check."""

from __future__ import annotations

import pytest
from scipy import stats as sps

from experimentkit import srm


def test_srm_balanced_counts_not_flagged():
    res = srm.srm_check([5000, 5000])
    assert res.chi2_stat == pytest.approx(0.0)
    assert res.p_value == pytest.approx(1.0)
    assert not res.srm_detected
    assert res.labels == ["arm_0", "arm_1"]


def test_srm_cookie_cats_like_counts():
    # 44,700 vs 45,489 (total 90,189) matches the well-known p ≈ 0.009.
    res = srm.srm_check({"gate_30": 44700, "gate_40": 45489}, alpha=0.05)
    assert res.total == 90189
    assert res.labels == ["gate_30", "gate_40"]
    expected = 90189 / 2
    chi2 = (44700 - expected) ** 2 / expected + (45489 - expected) ** 2 / expected
    assert res.chi2_stat == pytest.approx(chi2)
    assert res.p_value == pytest.approx(sps.chi2.sf(chi2, 1))
    assert 0.001 < res.p_value < 0.02
    assert res.srm_detected
    assert res.dof == 1
    assert sum(res.expected_counts) == pytest.approx(90189)


def test_srm_custom_ratios_and_mapping():
    res = srm.srm_check({"a": 100, "b": 300}, expected_ratios=[1, 3])
    assert res.chi2_stat == pytest.approx(0.0, abs=1e-12)
    assert res.p_value == pytest.approx(1.0)
    assert res.relative_differences == pytest.approx([0.0, 0.0])

    res2 = srm.srm_check([100, 200, 300], expected_ratios=[2, 2, 2], labels=["x", "y", "z"])
    assert res2.dof == 2
    assert res2.expected_counts == pytest.approx([200, 200, 200])


def test_srm_threshold_and_validation():
    res_loose = srm.srm_check([44700, 45489], alpha=0.001)
    assert not res_loose.srm_detected
    assert res_loose.p_value < 0.05
    with pytest.raises(ValueError):
        srm.srm_check([100])
    with pytest.raises(ValueError):
        srm.srm_check([0, 0])
    with pytest.raises(ValueError):
        srm.srm_check([100, 100], expected_ratios=[1, -1])
    with pytest.raises(ValueError):
        srm.srm_check([10, 10], alpha=0.0)


def test_srm_warning_small_expected():
    res = srm.srm_check([2, 2, 1])
    assert res.warning is not None


def test_srm_rejects_non_integer_counts():
    with pytest.raises(ValueError):
        srm.srm_check([10.5, 20.0])
    with pytest.raises(ValueError):
        srm.srm_check({"a": 10.2, "b": 20})
