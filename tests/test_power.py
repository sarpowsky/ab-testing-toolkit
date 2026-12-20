"""Tests for power / sample-size planning."""

from __future__ import annotations

import math

import pytest
from statsmodels.stats.power import NormalIndPower

from experimentkit import power


def test_power_two_means_matches_closed_form():
    delta, sigma, alpha, target = 0.2, 1.0, 0.05, 0.8
    res = power.power_two_means(delta, sigma, alpha=alpha, power=target)
    z_a = 1.959963984540054
    z_b = 0.8416212335729143
    expected = math.ceil((z_a + z_b) ** 2 * sigma**2 * 2 / delta**2)
    assert abs(res.n_per_arm - expected) <= 1
    assert res.n_treatment == res.n_per_arm
    assert res.n_total == 2 * res.n_per_arm
    assert 0.8 <= res.achieved_power < 0.805


def test_power_two_means_matches_statsmodels():
    res = power.power_two_means(delta=0.1, sigma=1.0, alpha=0.05, power=0.8)
    sm = NormalIndPower().solve_power(
        effect_size=0.1, alpha=0.05, power=0.8, ratio=1.0, alternative="two-sided"
    )
    # Statsmodels returns continuous n; our control-arm n is ceil-like.
    assert abs(res.n_per_arm - sm) <= 2


def test_power_two_means_ratio_and_one_sided():
    equal = power.power_two_means(0.5, 1.0, power=0.8)
    ratio2 = power.power_two_means(0.5, 1.0, power=0.8, ratio=2.0)
    # More treatment subjects per control lowers the required control arm size.
    assert ratio2.n_per_arm < equal.n_per_arm
    assert ratio2.n_treatment == 2 * ratio2.n_per_arm
    one_sided = power.power_two_means(0.5, 1.0, power=0.8, alternative="greater")
    assert one_sided.n_per_arm < equal.n_per_arm
    assert 0.8 <= one_sided.achieved_power < 0.805


def test_power_two_proportions_textbook_case():
    res = power.power_two_proportions(p1=0.10, p2=0.12, alpha=0.05, power=0.8)
    # Fleiss formula with pbar=0.11 gives ~3841 per arm.
    assert 3780 <= res.n_per_arm <= 3920
    assert res.mde == pytest.approx(0.02)
    assert res.mde_relative == pytest.approx(0.2)
    assert 0.8 <= res.achieved_power < 0.805
    assert res.n_total == 2 * res.n_per_arm


def test_power_proportions_mde_input_matches_p2_input():
    a = power.power_two_proportions(0.2, p2=0.22)
    b = power.power_two_proportions(0.2, mde=0.02)
    assert a.n_per_arm == b.n_per_arm
    assert a.achieved_power == pytest.approx(b.achieved_power)


def test_power_proportions_ratio_and_larger_effect_smaller_n():
    r1 = power.power_two_proportions(0.1, 0.12)
    r2 = power.power_two_proportions(0.1, 0.15)
    assert r2.n_per_arm < r1.n_per_arm
    unequal = power.power_two_proportions(0.1, 0.12, ratio=2.0)
    assert unequal.n_per_arm < r1.n_per_arm
    assert unequal.n_treatment == 2 * unequal.n_per_arm


def test_min_detectable_effect_mean_roundtrip():
    planned = power.power_two_means(0.2, 1.0, power=0.8)
    mde = power.min_detectable_effect_mean(sigma=1.0, n_per_arm=planned.n_per_arm)
    assert mde.mde <= 0.2 + 1e-9
    assert mde.achieved_power == pytest.approx(0.8, abs=1e-6)


def test_min_detectable_effect_proportion_roundtrip():
    planned = power.power_two_proportions(0.2, 0.22, power=0.8)
    mde = power.min_detectable_effect_proportion(p1=0.2, n_per_arm=planned.n_per_arm)
    assert mde.mde == pytest.approx(0.02, abs=5e-4)
    assert mde.achieved_power == pytest.approx(0.8, abs=1e-4)


def test_simulate_power_close_to_achieved():
    planned = power.power_two_means(0.2, 1.0, power=0.8)
    emp = power.simulate_power(
        "mean", planned.n_per_arm, effect=0.2, baseline=0.0, sigma=1.0, reps=800, seed=7
    )
    assert abs(emp - planned.achieved_power) < 0.05


def test_one_sided_direction_validation():
    # One-sided planning requires effect pointing in the tested direction.
    less = power.power_two_means(-0.5, 1.0, power=0.8, alternative="less")
    greater = power.power_two_means(0.5, 1.0, power=0.8, alternative="greater")
    assert less.n_per_arm == greater.n_per_arm
    with pytest.raises(ValueError):
        power.power_two_means(-0.5, 1.0, alternative="greater")
    with pytest.raises(ValueError):
        power.power_two_means(0.5, 1.0, alternative="less")
    less_p = power.power_two_proportions(0.2, 0.18, alternative="less")
    greater_p = power.power_two_proportions(0.2, 0.22, alternative="greater")
    assert less_p.n_per_arm > 0 and greater_p.n_per_arm > 0
    with pytest.raises(ValueError):
        power.power_two_proportions(0.2, 0.18, alternative="greater")
    with pytest.raises(ValueError):
        power.power_two_proportions(0.2, 0.22, alternative="less")


def test_one_sided_mde_directions():
    less = power.min_detectable_effect_mean(
        sigma=1.0, n_per_arm=100, alternative="less", baseline=5.0
    )
    assert less.mde > 0
    assert less.alternative_value == pytest.approx(5.0 - less.mde)
    assert less.achieved_power == pytest.approx(0.8, abs=1e-6)
    greater = power.min_detectable_effect_mean(
        sigma=1.0, n_per_arm=100, alternative="greater", baseline=5.0
    )
    assert greater.alternative_value == pytest.approx(5.0 + greater.mde)
    assert greater.achieved_power == pytest.approx(0.8, abs=1e-6)
    assert less.mde == pytest.approx(greater.mde)
    prop_less = power.min_detectable_effect_proportion(
        p1=0.2, n_per_arm=1000, alternative="less"
    )
    assert prop_less.alternative_value == pytest.approx(0.2 - prop_less.mde)
    assert prop_less.achieved_power == pytest.approx(0.8, abs=1e-4)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        power.power_two_means(0.0, 1.0)
    with pytest.raises(ValueError):
        power.power_two_means(0.2, -1.0)
    with pytest.raises(ValueError):
        power.power_two_proportions(0.5)
    with pytest.raises(ValueError):
        power.power_two_proportions(0.99, mde=0.05)
    with pytest.raises(ValueError):
        power.power_two_means(0.2, 1.0, alpha=1.5)
