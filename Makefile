.PHONY: install dev test lint typecheck security schemas docs readiness demo verify clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,otel]"

test:
	pytest -q --cov=openspecializer --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

typecheck:
	mypy openspecializer

security:
	bandit -q -c pyproject.toml -r openspecializer -lll

docs:
	python -m openspecializer.auditor.catalog

schemas:
	python -m openspecializer.schema_export

readiness:
	python scripts/production_readiness.py --json readiness-report.json

demo:
	openspecializer synth --out examples/data
	openspecializer run --config configs/support_triage.yaml --workdir runs --ephemeral-key

clean:
	rm -rf runs .coverage htmlcov .pytest_cache .mypy_cache .ruff_cache .hypothesis *.egg-info
