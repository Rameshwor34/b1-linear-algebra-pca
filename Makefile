# B1 - Linear Algebra & PCA from scratch
# `make all` is the definition-of-done entry point (spec section 17):
# fresh clone -> install -> lint -> tests+coverage -> experiments -> docs assets.

PYTHON ?= python3
PIP    ?= $(PYTHON) -m pip

.PHONY: all install lint test coverage bench bench-smoke docs clean

all: install lint coverage bench docs
	@echo "== B1 complete: coverage >= 90%, experiments E1-E8 written to bench/results + bench/figures =="

install:
	$(PIP) install -e ".[test,bench,dev]"

lint:
	ruff check src tests experiments bench scripts

test:
	$(PYTHON) -m pytest -q

coverage:
	$(PYTHON) -m pytest --cov=b1_linalg --cov-report=term-missing -q

bench:
	$(PYTHON) bench/run_bench.py

bench-smoke:
	$(PYTHON) bench/run_bench.py --only E2,E5 --quick

docs:
	$(PYTHON) scripts/make_doc_assets.py

clean:
	rm -rf .pytest_cache .coverage htmlcov src/*.egg-info *.egg-info build dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
