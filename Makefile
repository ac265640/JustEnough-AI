PY      ?= .venv/bin/python
PIP     ?= .venv/bin/pip
LOCAL_MODELS := qwen3:1.7b qwen3:4b-instruct llama3.2:3b

.PHONY: help setup models smoke test test-all lint typecheck fmt clean

help:
	@echo "setup      create .venv (Python 3.11) and install the package with dev extras"
	@echo "models     pull the local Ollama models"
	@echo "smoke      call every configured model role once cold, once warm; print a metered table"
	@echo "test       unit tests (no network)"
	@echo "test-all   unit + integration tests (needs Ollama and API keys)"
	@echo "lint       ruff"
	@echo "typecheck  mypy (strict on justenough.core)"

setup:
	test -d .venv || python3.11 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e ".[dev]"

models:
	@for m in $(LOCAL_MODELS); do ollama pull $$m; done

smoke:
	$(PY) -m justenough.cli.smoke

test:
	$(PY) -m pytest -q

test-all:
	$(PY) -m pytest -q -m "integration or not integration"

lint:
	$(PY) -m ruff check justenough tests

fmt:
	$(PY) -m ruff check --fix justenough tests
	$(PY) -m ruff format justenough tests

typecheck:
	$(PY) -m mypy

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
