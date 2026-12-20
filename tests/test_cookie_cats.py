"""Tests for the Cookie Cats case-study pipeline (synthetic data; no network)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cases.cookie_cats import analyze, data, report


def _synthetic_df(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_c = n // 2
    n_t = n - n_c
    version = ["gate_30"] * n_c + ["gate_40"] * n_t
    rng.shuffle(version)
    sg = rng.poisson(20, size=n).astype(int)
    sg[0] = 50000  # extreme outlier in one arm
    p1 = np.where(np.array(version) == "gate_40", 0.40, 0.46)
    p7 = np.where(np.array(version) == "gate_40", 0.15, 0.20)
    return pd.DataFrame(
        {
            "userid": np.arange(1, n + 1, dtype=int),
            "version": version,
            "sum_gamerounds": sg,
            "retention_1": rng.random(n) < p1,
            "retention_7": rng.random(n) < p7,
        }
    )


def _temp_config(tmp_path: Path, df: pd.DataFrame | None = None, sha: str | None = None) -> Path:
    cfg = {
        "dataset": {
            "name": "cookie_cats_test",
            "title": "synthetic",
            "source_page": "synthetic",
            "license_note": "synthetic test data",
            "urls": ["http://127.0.0.1:9/none"],
            "raw_path": str(tmp_path / "cookie_cats.csv"),
            "manifest_path": str(tmp_path / "manifest.json"),
            "expected_rows": len(df) if df is not None else None,
            "expected_columns": data.EXPECTED_COLUMNS,
            "expected_sha256": sha,
            "extreme_outlier_min_rounds": 10000,
        },
        "analysis": {
            "treatment": "gate_40",
            "control": "gate_30",
            "alpha": 0.05,
            "srm_alpha": 0.05,
            "metrics": ["retention_1", "retention_7", "sum_gamerounds"],
            "primary_retention_metrics": ["retention_1", "retention_7"],
            "power_target": 0.80,
            "bootstrap_reps": 40,
            "seed": 42,
        },
    }
    path = tmp_path / "cookie_cats.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_validate_cookie_cats_structure_and_errors():
    df = _synthetic_df()
    q = data.validate_cookie_cats(df, expected_rows=400)
    assert q["rows"] == 400
    assert q["missing_values"] == 0
    assert q["group_counts"]["gate_30"] + q["group_counts"]["gate_40"] == 400
    assert q["sum_gamerounds_summary"]["max"] == 50000
    assert set(q["version_levels"]) == {"gate_30", "gate_40"}

    with pytest.raises(data.DataValidationError):
        data.validate_cookie_cats(df.drop(columns=["retention_7"]), expected_rows=400)
    with pytest.raises(data.DataValidationError):
        data.validate_cookie_cats(df.iloc[:10], expected_rows=400)
    bad = df.astype({"retention_1": object})
    bad.loc[0, "retention_1"] = "maybe"
    with pytest.raises(data.DataValidationError):
        data.validate_cookie_cats(bad, expected_rows=400)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(data.DataValidationError):
        data.validate_cookie_cats(dup, expected_rows=None)


def test_load_cookie_cats_checksum_verification(tmp_path):
    df = _synthetic_df()
    csv_path = tmp_path / "cookie_cats.csv"
    df.to_csv(csv_path, index=False)
    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    cfg_ok = _temp_config(tmp_path, df=df, sha=sha)
    loaded = data.load_cookie_cats(path=csv_path, config_path=cfg_ok, verify_checksum=True)
    assert len(loaded) == 400
    cfg_bad = _temp_config(tmp_path, df=df, sha="0" * 64)
    with pytest.raises(data.DataValidationError):
        data.load_cookie_cats(path=csv_path, config_path=cfg_bad, verify_checksum=True)
    with pytest.raises(FileNotFoundError):
        data.load_cookie_cats(path=tmp_path / "missing.csv", config_path=cfg_ok)


def test_outlier_summary_and_binary_metric_logic():
    df = _synthetic_df()
    out = analyze.outlier_summary(df, 10000, treatment="gate_40", control="gate_30")
    assert out["n_flagged"] == 1
    assert out["excluded_rows"][0]["sum_gamerounds"] == 50000
    m = analyze.analyze_binary_metric(df, "retention_1", "gate_40", "gate_30")
    assert 0 < m["rate_control"] < 1 and 0 < m["rate_treatment"] < 1
    assert m["ci"][0] < m["diff"] < m["ci"][1]
    assert 0 < m["mde_absolute"] < 1
    assert "fisher_p_value" in m


def test_build_recommendation_logic():
    def mk(diff_pp: float, reject: bool) -> dict:
        return {
            "diff": diff_pp / 100,
            "diff_pp": diff_pp,
            "rate_control": 0.4,
            "rate_treatment": 0.4 + diff_pp / 100,
            "p_raw": 0.01 if reject else 0.4,
            "p_holm": 0.02 if reject else 0.8,
            "reject_holm": reject,
        }

    srm_ok = {
        "srm_detected": False,
        "chi2_stat": 0.1,
        "p_value": 0.75,
        "labels": ["gate_30", "gate_40"],
        "observed_proportions": [0.5, 0.5],
        "expected_ratios": [0.5, 0.5],
        "max_arm_share_deviation_pp": 0.0,
    }
    srm_bad = dict(srm_ok, srm_detected=True, p_value=0.009, max_arm_share_deviation_pp=0.44)

    harm = {"retention_1": mk(-0.5, False), "retention_7": mk(-1.0, True)}
    text, dec, caveats = analyze.build_recommendation(
        harm, ["retention_1", "retention_7"], srm_bad, "gate_40", "gate_30"
    )
    assert dec["ship_gate_40"] is False
    assert dec["recommended_arm"] == "gate_30"
    assert "Do not ship" in text and "SRM caveat" in text
    assert any("SRM" in c for c in caveats)

    gain = {"retention_1": mk(0.5, False), "retention_7": mk(1.2, True)}
    text2, dec2, _ = analyze.build_recommendation(
        gain, ["retention_1", "retention_7"], srm_ok, "gate_40", "gate_30"
    )
    assert dec2["ship_gate_40"] is True
    assert "Ship gate_40" in text2

    mixed = {"retention_1": mk(1.0, True), "retention_7": mk(-0.2, False)}
    _, dec3, _ = analyze.build_recommendation(
        mixed, ["retention_1", "retention_7"], srm_ok, "gate_40", "gate_30"
    )
    # One metric negative point estimate prevents shipping under the rule.
    assert dec3["ship_gate_40"] is False


def test_end_to_end_synthetic_pipeline_and_report(tmp_path):
    df = _synthetic_df()
    csv_path = tmp_path / "cookie_cats.csv"
    df.to_csv(csv_path, index=False)
    cfg_path = _temp_config(tmp_path, df=df, sha=None)
    out_json = tmp_path / "cookie_cats.json"
    results = analyze.run_analysis(
        config_path=cfg_path, data_path=csv_path, out_path=out_json, bootstrap_reps=30
    )
    assert out_json.exists()
    assert results["dataset"]["rows"] == 400
    assert set(results["metrics"]) == {"retention_1", "retention_7", "sum_gamerounds"}
    for m in results["metrics"].values():
        assert 0 <= m["p_raw"] <= 1 and 0 <= m["p_holm"] <= 1
        assert m["reject_holm"] == (m["p_holm"] <= 0.05)
    assert "recommendation" in results and isinstance(results["caveats"], list)
    assert results["sensitivity"]["outlier_exclusion"]["outlier_detection"]["n_flagged"] == 1
    assert results["data_quality"]["rows"] == 400
    # Figure + markdown generation from JSON-derived results.
    paths = report.write_cookie_cats_outputs(
        results,
        data_path=csv_path,
        figures_dir=tmp_path / "figures",
        report_path=tmp_path / "reports" / "cookie_cats_report.md",
        make_figures=True,
    )
    assert len(paths["figure_paths"]) == 4
    for fig in paths["figure_paths"]:
        assert Path(fig).exists() and Path(fig).stat().st_size > 1000
    md = Path(paths["report_path"]).read_text()
    assert "# Cookie Cats A/B Test" in md
    assert "Recommendation" in md
    assert "retention_7" in md and "Holm" in md and "SRM" in md
    # No hard-coded raw data written to JSON path issues; JSON serialisable.
    loaded = json.loads(out_json.read_text())
    assert loaded["multiplicity"]["primary_method"] == "holm"
