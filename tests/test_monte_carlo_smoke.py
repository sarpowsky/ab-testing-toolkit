"""Fast smoke test for the Monte Carlo validation harness (reduced reps)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from validation.monte_carlo import (
    fast_config,
    load_config,
    run_sequential_peeking,
    run_validation,
    save_figures,
)


def test_exact_type1_helper_calibrated():
    from validation.monte_carlo import exact_type1_two_proportions

    exact = exact_type1_two_proportions(200, 200, 0.1, 0.05)
    assert 0.03 < exact < 0.07
    assert exact_type1_two_proportions(50, 50, 0.2, 0.1) == pytest.approx(
        exact_type1_two_proportions(50, 50, 0.2, 0.1), rel=1e-12
    )


def _tiny_config() -> dict:
    root = Path(__file__).resolve().parents[1]
    cfg = fast_config(load_config(root / "configs" / "mc.yaml"))
    cfg["power_grid"]["reps"] = 30
    cfg["cuped"]["reps"] = 15
    cfg["ratio"]["reps"] = 20
    cfg["ratio"]["bootstrap"]["reps_datasets"] = 4
    cfg["ratio"]["bootstrap"]["resamples"] = 50
    cfg["bayesian"]["reps"] = 10
    cfg["bayesian"]["n_draws"] = 1200
    cfg["bayesian"]["length_comparison"]["n_small"] = 40
    cfg["bayesian"]["length_comparison"]["n_large"] = 400
    cfg["sequential_peeking"]["reps"] = 300
    return cfg


def test_validation_harness_smoke(tmp_path):
    cfg_path = tmp_path / "mc.yaml"
    with open(cfg_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_tiny_config(), fh)
    out = tmp_path / "mc_validation.json"
    figs = tmp_path / "figures"
    results = run_validation(
        config_path=cfg_path, fast=False, out_path=out, figures_dir=figs, make_figures=True
    )
    assert out.exists()
    assert (figs / "mc_power_calibration.png").exists()
    assert (figs / "mc_peeking.png").exists()
    loaded = json.loads(out.read_text())
    assert loaded["power_grid_summary"]["n_cells"] == 108
    assert len(loaded["power_grid"]) == 108
    assert set(loaded["pass_flags"]) == {
        "power_grid_all_cells",
        "cuped",
        "ratio",
        "bayesian",
        "sequential_fwer",
    }
    seq = loaded["sequential_peeking"]
    for key in (
        "always_peek_fp",
        "obf_fwer",
        "sequential_power",
        "fixed_power_nominal",
        "power_cost_pp",
        "looks",
        "reps",
        "seed",
    ):
        assert key in seq
    assert seq["looks"] == 14
    assert 0 < seq["always_peek_fp"] < 1
    assert loaded["cuped"]["by_rho"][0]["rho"] == 0.3
    assert loaded["ratio"]["null_type1_error"] >= 0
    assert "binary" in loaded["bayesian"]
    assert "figures" in loaded
    # Small sequential-only run is fast and schema-stable.
    r = run_sequential_peeking(_tiny_config())
    assert r["reps"] == 300 and len(r["obf_boundaries_z"]) == 14
    # save_figures callable standalone on results.
    files = save_figures(results, tmp_path / "figs2")
    assert len(files) == 2
