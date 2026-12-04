PY      ?= .venv/bin/python
PIP     ?= .venv/bin/pip
LOCAL_MODELS := qwen3:1.7b qwen3:4b-instruct llama3.2:3b

.PHONY: help setup models smoke priors mockdb sweep data oracle baselines test test-all lint typecheck fmt clean

help:
	@echo "setup      create .venv (Python 3.11) and install the package with dev extras"
	@echo "models     pull the local Ollama models"
	@echo "smoke      call every configured model role once cold, once warm; print a metered table"
	@echo "priors     measure node latency and cost priors into configs/catalogue.yaml"
	@echo "sweep      run every graph template live, including an outage drill"
	@echo "mockdb     rebuild the deterministic mock enterprise database"
	@echo "data       build the 1,000-item benchmark and its train/cal/test splits"
	@echo "oracle     label every feasible template on train + cal (data/oracle/*.parquet)"
	@echo "baselines  run the six baselines on the test split (runs/baselines/summary.md)"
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

priors:  ## measure node latency/cost priors -> configs/catalogue.yaml (small Gemini spend)
	$(PY) -m justenough.cli.priors

sweep:  ## run every graph template once on live models, plus an injected Gemini outage
	$(PY) -m justenough.cli.sweep

mockdb:
	$(PY) -c "from justenough.nodes.mock_db import build_mock_db; print(build_mock_db())"

data:  ## downloads GSM8K, MMLU, SQuAD v2 and MedMCQA from the Hugging Face hub
	$(PY) -m bench.build_dataset

oracle:  ## live model calls; reruns replay runs/response_cache.db for free
	$(PY) -m bench.run_oracle

baselines:
	$(PY) -m bench.run_baselines

test:
	$(PY) -m pytest -q

test-all:
	$(PY) -m pytest -q -m "integration or not integration"

lint:
	$(PY) -m ruff check justenough bench tests

fmt:
	$(PY) -m ruff check --fix justenough tests
	$(PY) -m ruff format justenough tests

typecheck:
	$(PY) -m mypy

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
