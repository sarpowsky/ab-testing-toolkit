"""Tests for Bayesian readouts."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate
from scipy import stats as sps

from experimentkit import bayesian


def test_beta_binomial_posterior_and_probability_closed_form():
    res = bayesian.bayes_binary(
        successes_t=120, trials_t=1000, successes_c=100, trials_c=1000,
        prior_a=1, prior_b=1, n_draws=50_000, seed=1,
    )
    assert res.posterior_a_treatment == 121 and res.posterior_b_treatment == 881
    assert res.posterior_a_control == 101 and res.posterior_b_control == 901
    assert res.posterior_mean_treatment == pytest.approx(121 / 1002)
    # Cross-check P(p_t > p_c) with direct numerical integral.
    integral, _ = integrate.quad(
        lambda x: sps.beta.pdf(x, 121, 881) * sps.beta.cdf(x, 101, 901), 0, 1
    )
    assert res.probability_treat_better == pytest.approx(integral, abs=1e-6)
    # Compare against Monte Carlo.
    rng = np.random.default_rng(7)
    mc = np.mean(rng.beta(121, 881, 100_000) > rng.beta(101, 901, 100_000))
    assert abs(res.probability_treat_better - mc) < 0.006
    assert res.diff_ci_lower < res.diff_mean < res.diff_ci_upper
    assert res.relative_lift_ci_lower < res.relative_lift_mean < res.relative_lift_ci_upper
    assert res.expected_loss_treatment < res.expected_loss_control
    expected_decision = (
        "ship_treatment"
        if res.probability_treat_better >= 0.95 and res.expected_loss_treatment < res.expected_loss_control
        else "keep_control"
    )
    assert res.recommendation == expected_decision


def test_expected_loss_closed_form_uniform_case():
    # With Beta(1,1) priors and 0 successes out of 0 trials (not allowed by API),
    # instead test the underlying helper on U(0,1) vs U(0,1): E[(Y-X)+] = 1/6.
    el = bayesian._expected_loss_beta(1.0, 1.0, 1.0, 1.0)
    assert el == pytest.approx(1 / 6, abs=1e-5)
    # General identity: EL_treat - EL_control = E[p_c - p_t].
    a_t, b_t, a_c, b_c = 12.0, 88.0, 10.0, 90.0
    el_t = bayesian._expected_loss_beta(a_c, b_c, a_t, b_t)
    el_c = bayesian._expected_loss_beta(a_t, b_t, a_c, b_c)
    mean_gap = a_c / (a_c + b_c) - a_t / (a_t + b_t)
    assert el_t - el_c == pytest.approx(mean_gap, abs=1e-6)


def test_beta_binomial_null_calibration_and_cri_coverage():
    rng = np.random.default_rng(11)
    # Under equal arms, P(B>A) should be ~uniform around 0.5 on average;
    # with equal counts exactly 0.5 by symmetry.
    equal = bayesian.bayes_binary(100, 500, 100, 500, n_draws=20_000, seed=3)
    assert equal.probability_treat_better == pytest.approx(0.5, abs=1e-6)
    assert equal.expected_loss_treatment == pytest.approx(equal.expected_loss_control, abs=1e-6)
    # Coverage of 95% CrI for the true difference under equal-arm null.
    reps = 300
    covered = 0
    probs = []
    for _ in range(reps):
        p = 0.2
        st, sc = rng.binomial(400, p, size=2)
        res = bayesian.bayes_binary(st, 400, sc, 400, n_draws=10_000, seed=5)
        covered += res.diff_ci_lower <= 0.0 <= res.diff_ci_upper
        probs.append(res.probability_treat_better)
    assert 0.90 <= covered / reps <= 0.99
    # P(B>A) distribution under null averages ~0.5.
    assert abs(np.mean(probs) - 0.5) < 0.03


def test_bayes_binary_expected_loss_decreases_with_data():
    small = bayesian.bayes_binary(60, 1000, 50, 1000, n_draws=20_000, seed=1)
    large = bayesian.bayes_binary(600, 10000, 500, 10000, n_draws=20_000, seed=1)
    assert large.expected_loss_treatment < small.expected_loss_treatment
    assert large.probability_treat_better > small.probability_treat_better


def test_bayes_normal_closed_form_and_properties():
    rng = np.random.default_rng(12)
    y_t = rng.normal(1.2, 1.0, size=400)
    y_c = rng.normal(1.0, 1.0, size=400)
    res = bayesian.bayes_normal(y_t, y_c, n_draws=5000, seed=2)
    diff_mean = y_t.mean() - y_c.mean()
    diff_sd = np.sqrt(y_t.var(ddof=1) / 400 + y_c.var(ddof=1) / 400)
    assert res.diff_mean == pytest.approx(diff_mean)
    assert res.diff_sd == pytest.approx(diff_sd)
    assert res.probability_treat_better == pytest.approx(sps.norm.cdf(diff_mean / diff_sd))
    # Expected loss exact normal: E[max(D,0)] = s φ(δ/s) + δ Φ(δ/s).
    z = diff_mean / diff_sd
    el_control = diff_sd * sps.norm.pdf(z) + diff_mean * sps.norm.cdf(z)
    assert res.expected_loss_control == pytest.approx(el_control, abs=1e-10)
    assert 0 <= res.expected_loss_treatment <= res.expected_loss_control
    # CrI equals normal interval.
    z_crit = sps.norm.ppf(0.975)
    assert res.ci_lower == pytest.approx(diff_mean - z_crit * diff_sd)
    assert res.ci_upper == pytest.approx(diff_mean + z_crit * diff_sd)


def test_bayes_normal_prior_shrinks_and_null_calibration():
    rng = np.random.default_rng(13)
    y = rng.normal(0.0, 1.0, size=50)
    flat = bayesian.bayes_normal(y, y[:20], n_draws=2000, seed=1)
    prior = bayesian.bayes_normal(
        y, y[:20], prior_mu=10.0, prior_sd=0.5, n_draws=2000, seed=1
    )
    assert abs(prior.posterior_mean_treatment - 10.0) < abs(
        flat.posterior_mean_treatment - 10.0
    )
    assert prior.posterior_sd_treatment < flat.posterior_sd_treatment
    # CrI coverage under null across simulations.
    reps = 400
    covered = 0
    probs = []
    for _ in range(reps):
        yt = rng.normal(0.0, 1.0, size=100)
        yc = rng.normal(0.0, 1.0, size=100)
        r = bayesian.bayes_normal(yt, yc, n_draws=1000, seed=3)
        covered += r.ci_lower <= 0.0 <= r.ci_upper
        probs.append(r.probability_treat_better)
    assert 0.91 <= covered / reps <= 0.985
    assert abs(np.mean(probs) - 0.5) < 0.04


def test_recommend_and_validation():
    rec = bayesian.recommend(0.97, 0.001, threshold=0.95, max_expected_loss=0.01)
    assert rec.decision == "ship_treatment"
    rec2 = bayesian.recommend(0.80, 0.001, threshold=0.95)
    assert rec2.decision == "keep_control"
    rec3 = bayesian.recommend(0.99, 0.5, threshold=0.95, max_expected_loss=0.01)
    assert rec3.decision == "keep_control"
    # Zero sample SD with a proper prior should concentrate at the observed mean.
    degenerate = bayesian.bayes_normal_from_summary(
        5.0, 0.0, 100, 3.0, 0.0, 100, prior_mu=0.0, prior_sd=1.0, n_draws=1000, seed=1
    )
    assert degenerate.posterior_mean_treatment == 5.0
    assert degenerate.posterior_sd_treatment == 0.0
    assert degenerate.diff_mean == 2.0
    assert degenerate.probability_treat_better == 1.0
    with pytest.raises(ValueError):
        bayesian.bayes_binary(10, 5, 1, 100)
    with pytest.raises(ValueError):
        bayesian.bayes_normal([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        bayesian.recommend(1.2, 0.0)
