PY      ?= .venv/bin/python
PIP     ?= .venv/bin/pip
LOCAL_MODELS := qwen3:1.7b qwen3:4b-instruct llama3.2:3b

.PHONY: help setup models smoke priors mockdb sweep data oracle baselines train sim replay drift bench ablations gateway demo ui ui-data test test-all lint typecheck fmt clean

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
	@echo "train      fit the need estimator and reliability engine; replay the controller; fit LTT gates"
	@echo "sim        offline optimizer simulation on cal (Phase 6 exit check)"
	@echo "drift      drift-injection experiment, with and without learning"
	@echo "bench      frozen test-split run through the gateway + ablations -> runs/bench/final.md"
	@echo "gateway    start the OpenAI-compatible gateway on :8000"
	@echo "ui         start Mission Control on :3000 (proxies /v1 to the gateway)"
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

train:  ## estimator -> reliability -> controller replay + gates (no model calls)
	$(PY) -m bench.train_estimator
	$(PY) -m bench.train_reliability
	$(PY) -m bench.replay_controller

sim:
	$(PY) -m bench.simulate_optimizer

drift:
	$(PY) -m bench.drift_experiment

ablations:  ## needs test-split oracle labels: python -m bench.run_oracle --splits test
	$(PY) -m bench.ablations

bench: ablations
	$(PY) -m bench.run_bench

gateway:
	$(PY) -m justenough.gateway.app

demo:  ## gateway that replays recorded responses first (safe on a busy free tier)
	JE_RESPONSE_CACHE=runs/demo_cache.db $(PY) -m justenough.gateway.app

ui-data:
	mkdir -p frontend/public/bench
	cp runs/optimizer_sim_balanced.json runs/controller_replay.json runs/reliability_report.json frontend/public/bench/ 2>/dev/null || true
	cp runs/drift_mock_db.json frontend/public/bench/ 2>/dev/null || true
	cp runs/bench/final.json frontend/public/bench/ 2>/dev/null || true

ui: ui-data
	cd frontend && npm install && npm run dev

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
