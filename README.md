# experimentkit — A/B Testing & Experimentation Toolkit

Installable Python library for experiment analysis and power planning: power analysis,
group-sequential testing with Lan–DeMets alpha spending, CUPED variance reduction,
delta-method inference for ratio metrics, Bayesian readouts, multiple-testing correction
and sample-ratio-mismatch checks — validated by Monte Carlo simulation and applied to the
Cookie Cats 90,189-user mobile game experiment.

This README is expanded in the final report phase; see `reports/REPORT.md` for the full
methodology and results.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -c "import experimentkit; print(experimentkit.__version__)"
.venv/bin/pytest -q
```

## License

MIT — see `LICENSE`. The Cookie Cats dataset belongs to Tactile Games and is distributed
via Kaggle (`yufengg/cookie-cats`) for educational/research use; raw data is not committed
to this repository.
