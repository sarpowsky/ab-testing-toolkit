"""Smoke tests for the Streamlit app using streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def _new_app() -> AppTest:
    root = Path(__file__).resolve().parents[1]
    return AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=90)


def test_app_renders_all_seven_tabs_without_exception():
    at = _new_app().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert len(at.tabs) == 7
    assert any("experimentkit" in t.value for t in at.title)


def test_app_controls_work_across_tabs():
    at = _new_app().run()
    assert not at.exception
    # Power tab: switch to continuous metric.
    at.selectbox(key="pwr_metric").set_value("Continuous (mean)")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Sequential tab: change number of looks and spending function.
    at.slider(key="seq_k").set_value(5)
    at.selectbox(key="seq_spending").set_value("pocock")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Ratio tab: switch to summary-statistics mode.
    at.radio(key="ratio_mode").set_value("Summary statistics")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Bayesian tab: switch to continuous metric.
    at.radio(key="bayes_metric").set_value("Continuous (Normal–Normal)")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Multiplicity tab: switch correction method.
    at.selectbox(key="mult_method").set_value("benjamini-hochberg")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
