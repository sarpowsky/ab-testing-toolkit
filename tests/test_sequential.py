"""Tests for sequential testing, alpha spending and group-sequential boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from experimentkit import sequential


def test_alpha_spent_endpoints_and_monotonicity():
    assert sequential.alpha_spent(0.0, alpha=0.05, spending="obf") == 0.0
    assert sequential.alpha_spent(1.0, alpha=0.05, spending="obf") == pytest.approx(0.05)
    assert sequential.alpha_spent(1.0, alpha=0.05, spending="pocock") == pytest.approx(0.05)
    ts = np.linspace(0.05, 1.0, 20)
    for sp in ("obf", "pocock"):
        vals = sequential.alpha_spent(ts, alpha=0.05, spending=sp)
        assert np.all(np.diff(vals) >= -1e-12)
        assert vals[-1] == pytest.approx(0.05)


def test_alpha_spent_obf_formula():
    # Compare against explicit formula.
    alpha, t = 0.05, 0.5
    z = stats.norm.ppf(1 - alpha / 2)
    expected = 2 * (1 - stats.norm.cdf(z / np.sqrt(t)))
    assert sequential.alpha_spent(t, alpha=alpha, spending="obf") == pytest.approx(expected)


def test_boundaries_single_look_equals_fixed_horizon():
    b = sequential.sequential_boundaries(1, alpha=0.05, spending="obf")
    z_crit = stats.norm.ppf(0.975)
    assert b.boundary_z[0] == pytest.approx(z_crit, abs=5e-3)
    assert b.boundary_p[0] == pytest.approx(0.05, abs=1e-3)
    assert b.crossing_probability[-1] == pytest.approx(0.05, abs=1e-6)


def test_obf_boundaries_stricter_early_and_near_calibrated():
    b = sequential.sequential_boundaries(5, alpha=0.05, spending="obf")
    assert b.boundary_z[0] > 2.7  # early OBF look is very strict
    assert b.boundary_z[0] > b.boundary_z[-1]
    assert b.boundary_z[-1] > 1.9 and b.boundary_z[-1] < 2.2
    assert b.cumulative_alpha_spent[-1] == pytest.approx(0.05)
    assert sum(b.alpha_increment) == pytest.approx(0.05)
    # Numerical crossing probability should match the spending function closely.
    assert b.crossing_probability[0] == pytest.approx(b.cumulative_alpha_spent[0], abs=1e-4)
    assert b.crossing_probability[-1] == pytest.approx(b.cumulative_alpha_spent[-1], abs=5e-3)


def test_pocock_boundaries_more_constant():
    obf = sequential.sequential_boundaries(5, alpha=0.05, spending="obf")
    poc = sequential.sequential_boundaries(5, alpha=0.05, spending="pocock")
    # Pocock spends much more early and has a flatter boundary profile.
    assert poc.boundary_z[0] < obf.boundary_z[0]
    assert poc.boundary_z[-1] > obf.boundary_z[-1]
    spread_poc = max(poc.boundary_z) - min(poc.boundary_z)
    spread_obf = max(obf.boundary_z) - min(obf.boundary_z)
    assert spread_poc < spread_obf


def test_custom_information_fractions():
    t = [0.25, 0.5, 1.0]
    b = sequential.sequential_boundaries(3, alpha=0.05, spending="obf", t=t)
    assert b.information_fractions == t
    assert b.boundary_z[0] > b.boundary_z[-1]
    with pytest.raises(ValueError):
        sequential.sequential_boundaries(3, t=[0.5, 0.2, 1.0])
    with pytest.raises(ValueError):
        sequential.sequential_boundaries(3, t=[0.2, 0.5, 0.9])


def test_always_peek_false_positive_rate_inflation():
    # 14 equally-spaced looks inflates naive two-sided 5% testing to ~22%.
    fpr = sequential.always_peek_false_positive_rate(14, alpha=0.05)
    assert 0.21 < fpr < 0.24
    assert sequential.always_peek_false_positive_rate(1, alpha=0.05) == pytest.approx(
        0.05, abs=0.001
    )


def test_boundary_crossing_probability_calibrated():
    b = sequential.sequential_boundaries(4, alpha=0.05, spending="obf")
    p = sequential.boundary_crossing_probability(b.boundary_z, t=b.information_fractions)
    assert p == pytest.approx(0.05, abs=0.006)


def test_analyze_interim_reject_and_continue():
    b = sequential.sequential_boundaries(3, alpha=0.05, spending="obf")
    # Huge z always rejects.
    r = sequential.analyze_interim(z_stat=5.0, look_index=1, boundaries=b)
    assert r.reject and r.decision == "reject"
    assert r.boundary_z == b.boundary_z[1]
    assert r.alpha_spent == b.cumulative_alpha_spent[1]
    assert r.nominal_p == pytest.approx(2 * stats.norm.sf(5.0))
    # z=2 at early look does not cross strict OBF boundary.
    r2 = sequential.analyze_interim(effect=0.2, se=0.1, look_index=0, boundaries=b)
    assert r2.z_stat == pytest.approx(2.0)
    assert not r2.reject and r2.decision == "continue"
    # Default boundaries from n_looks.
    r3 = sequential.analyze_interim(z_stat=2.0, look_index=0, n_looks=4)
    assert not r3.reject


def test_analyze_interim_validation():
    b = sequential.sequential_boundaries(2)
    with pytest.raises(ValueError):
        sequential.analyze_interim(look_index=2, boundaries=b, z_stat=1.0)
    with pytest.raises(ValueError):
        sequential.analyze_interim(look_index=0, boundaries=b)
    with pytest.raises(ValueError):
        sequential.analyze_interim(z_stat=1.0, look_index=0, n_looks=0)
    # Total number of looks cannot be inferred from look_index alone.
    with pytest.raises(ValueError):
        sequential.analyze_interim(z_stat=2.0, look_index=2)


def test_boundaries_to_dict_and_crossing_not_tautological():
    b = sequential.sequential_boundaries(4, alpha=0.05, spending="obf")
    d = b.to_dict()
    assert len(d["boundary_z"]) == 4
    assert d["crossing_probability"][-1] == pytest.approx(0.05, abs=0.006)
    # Crossing probability is independently calibrated from the barriers.
    manual = sequential.boundary_crossing_probability(b.boundary_z)
    assert d["crossing_probability"][-1] == pytest.approx(manual, abs=2e-4)


@pytest.mark.slow
def test_simulation_calibration_small_looks():
    """Simulate Brownian z-paths under H0 and check OBF crossing ≈ alpha."""
    rng = np.random.default_rng(123)
    k = 4
    alpha = 0.05
    reps = 4000
    bounds = sequential.sequential_boundaries(k, alpha=alpha, spending="obf", grid_size=801)
    t = np.asarray(bounds.information_fractions)
    # Independent increments: Z_k = sqrt(t_k) * cumulative sum of normal increments.
    dt = np.diff(np.concatenate([[0.0], t]))
    incr = rng.normal(size=(reps, k)) * np.sqrt(dt)
    z_paths = np.cumsum(incr, axis=1) / np.sqrt(t)
    crossed = np.any(np.abs(z_paths) >= np.asarray(bounds.boundary_z), axis=1)
    emp = crossed.mean()
    se = np.sqrt(alpha * (1 - alpha) / reps)
    assert abs(emp - alpha) <= 4 * se + 0.005
    # Fixed-horizon crossing at final look should be about 5% only at last look.
    last_only = (np.abs(z_paths[:, -1]) >= bounds.boundary_z[-1]) & ~np.any(
        np.abs(z_paths[:, :-1]) >= np.asarray(bounds.boundary_z)[:-1], axis=1
    )
    assert last_only.mean() < 0.05
