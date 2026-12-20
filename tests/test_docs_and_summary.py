"""Tests for summary schema, report builders and consistency of docs numbers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experimentkit import __version__
from scripts import build_report

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def test_summary_schema_and_alignment():
    summary = _load("results/summary.json")
    assert summary["run"]["seed"] == 42
    assert summary["library"]["version"] == __version__
    assert summary["library"]["installable"] is True
    assert set(summary["library"]["modules"]) == {
        "power",
        "stats",
        "sequential",
        "cuped",
        "ratio",
        "bayesian",
        "multiplicity",
        "srm",
    }
    mc = summary["mc_validation"]
    assert mc["config"]["reps"] == 4000
    assert mc["power_grid_summary"]["n_cells"] == 108
    assert len(mc["power_grid"]) == 108
    seq = mc["sequential_peeking"]
    for key in (
        "looks",
        "alpha",
        "reps",
        "nominal_fp",
        "always_peek_fp",
        "obf_fwer",
        "fixed_power",
        "sequential_power",
        "power_cost_pp",
        "se",
    ):
        assert key in seq
    assert seq["looks"] == 14 and seq["reps"] == 5000
    assert set(seq["se"]) >= {
        "always_peek_fp",
        "obf_fwer",
        "sequential_power",
        "power_cost_pp",
    }
    cc = summary["cookie_cats"]
    assert cc["rows"] == 90189  # convenience alias if present? check dataset fallback
    assert cc["groups"]["gate_30"] + cc["groups"]["gate_40"] == 90189
    assert cc["srm"]["detected"] is True
    assert cc["recommendation"]
    assert set(cc["metrics"]) == {"retention_1", "retention_7", "sum_gamerounds"}
    for m in cc["metrics"].values():
        assert "p_raw" in m and "p_holm" in m and "ci" in m
    al = summary["alignment"]
    assert al["items"]
    assert any("always_peek" in d for d in al["divergences"])
    assert any("obf_power_cost" in d for d in al["divergences"])
    assert "cookie_cats_90189_rows_and_stakeholder_readout" in al["targets_met"]


def test_builders_render_from_saved_json(tmp_path):
    mc = _load("results/mc_validation.json")
    cc = _load("results/cookie_cats.json")
    summary = build_report.build_summary(mc, cc)
    report = build_report.render_report(summary)
    cva = build_report.render_cv_alignment(summary)
    assert "## 3. Monte Carlo validation" in report
    assert "## 4. Cookie Cats case study" in report
    assert "diverges — flag CV line" in cva
    assert "cookie_cats_rows" in cva
    assert "Full target-vs-measured detail" in report
    # All generated numbers derive from summary values.
    seq = summary["mc_validation"]["sequential_peeking"]
    assert f"{seq['always_peek_fp']*100:.2f}%" in report
    assert f"{seq['obf_fwer']*100:.2f}%" in report
    assert f"{seq['sequential_power']*100:.2f}%" in report
    assert f"{seq['power_cost_pp']:.2f}" in report
    assert "90,189" in report
    out = tmp_path / "summary.json"
    out.write_text(json.dumps(summary))
    assert json.loads(out.read_text())["library"]["version"] == __version__


def test_cv_alignment_and_readme_numbers_match_summary():
    summary = _load("results/summary.json")
    seq = summary["mc_validation"]["sequential_peeking"]
    cc = summary["cookie_cats"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    demo = (ROOT / "docs" / "DEMO.md").read_text(encoding="utf-8")
    cva = (ROOT / "docs" / "cv-alignment.md").read_text(encoding="utf-8")
    report = (ROOT / "reports" / "REPORT.md").read_text(encoding="utf-8")
    cc_report = (ROOT / "reports" / "cookie_cats_report.md").read_text(encoding="utf-8")
    cc_report_norm = cc_report.replace("\u2212", "-")

    expected = {
        "peek_mc": f"{seq['always_peek_fp']*100:.2f}%",
        "peek_se": f"{seq['always_peek_fp_se']*100:.2f}%",
        "peek_analytic": f"{seq['always_peek_analytic']*100:.2f}%",
        "fwer": f"{seq['obf_fwer']*100:.2f}%",
        "seq_power": f"{seq['sequential_power']*100:.2f}%",
        "cost": f"{seq['power_cost_pp']:.2f}",
        "cost_se": f"{seq['power_cost_pp_se']:.2f}",
    }
    for key, value in expected.items():
        assert value in readme, f"README missing {key}={value}"
    for key in ("peek_mc", "fwer", "seq_power", "cost"):
        assert expected[key] in demo, f"DEMO missing {key}"
        assert expected[key] in cva, f"cv-alignment missing {key}"
        assert expected[key] in report, f"REPORT missing {key}"

    r7 = cc["metrics"]["retention_7"]
    r1 = cc["metrics"]["retention_1"]
    srm = cc["srm"]
    readme_norm = readme.replace("\u2212", "-")
    assert f"{r7['diff_pp']:+.2f} pp" in readme_norm
    assert f"{r7['p_holm']:.4f}" in readme_norm
    assert f"{r1['diff_pp']:+.2f} pp" in readme_norm
    assert f"{srm['p_value']:.5f}" in readme_norm
    assert f"{r7['diff_pp']:+.2f} pp" in cc_report_norm
    assert f"{srm['p_value']:.5f}" in cc_report_norm
    assert "conditional on srm audit" in cc_report.lower()
    assert "current gate at level 30" in cc_report.lower() or "keep the gate at level 30" in cc_report.lower()


def test_cv_alignment_flags_required_divergences():
    cva = (ROOT / "docs" / "cv-alignment.md").read_text(encoding="utf-8")
    assert "always_peek_fp" in cva and "diverges" in cva
    assert "obf_power_cost" in cva and "diverges" in cva
    assert "6.0 pp" in cva and "18%" in cva
    assert "MC noise" in cva or "Monte Carlo noise" in cva
    assert "rho^2" in cva or "ρ²" in cva


def test_readme_quickstart_snippets_run():
    """Execute the quickstart code block from README to prevent drift."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start = readme.index("### Quickstart snippets")
    code_start = readme.index("```python", start) + len("```python")
    code_end = readme.index("```", code_start)
    code = readme[code_start:code_end]
    ns: dict = {}
    exec(code, ns, ns)


@pytest.mark.parametrize(
    "path",
    [
        "reports/REPORT.md",
        "reports/cookie_cats_report.md",
        "docs/cv-alignment.md",
        "docs/DEMO.md",
        "docs/next-steps.md",
        "README.md",
    ],
)
def test_deliverable_docs_exist_and_nonempty(path):
    p = ROOT / path
    assert p.exists() and p.stat().st_size > 500, path
