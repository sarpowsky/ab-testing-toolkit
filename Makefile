PYTHON ?= python
VENV ?= .venv
BIN := $(VENV)/bin
ifeq ($(wildcard $(BIN)/python),)
BIN := $(dir $(shell which $(PYTHON)))
endif

.PHONY: help install test lint validate report app data clean all

help:
	@echo "Targets: install test lint validate report app data clean"

install:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -e ".[dev]"

test:
	$(BIN)/pytest -q

lint:
	$(BIN)/ruff check src validation cases scripts app tests

validate:
	$(BIN)/python scripts/run_validation.py

report:
	$(BIN)/python scripts/run_cookie_cats.py
	$(BIN)/python scripts/build_report.py

app:
	$(BIN)/streamlit run app/streamlit_app.py

data:
	$(BIN)/python scripts/download_data.py

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
