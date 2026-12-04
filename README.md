# JustEnough AI

**Adaptive inference that spends just enough compute on every request.**

JustEnough AI is an adaptive inference engine delivered as a drop-in, OpenAI-compatible
gateway. Each caller attaches an **Inference Policy** to its requests (cost cap, latency
cap, target error rate `alpha`, privacy level, and whether abstaining is allowed). For every
request the engine works out what the request actually needs, plans the cheapest
computation graph that satisfies the policy, checks the answer against a calibrated
reliability gate, and repairs only what is weak.

> Status: under active development for SNH'26. This README is completed as each build
> phase lands; every number in it will come from a reproducible run in this repository.

## Build progress

| Stage | Phase | Status |
|---|---|---|
| A. Core engine | 1. Foundations and Inference Policy contracts | done |
| | 2. Capability nodes | planned |
| | 3. Graph runtime and self-healing | planned |
| B. Evidence base | 4. Dataset, harness, baselines and oracle labels | planned |
| C. Intelligence | 5. Need estimator | planned |
| | 6. Adaptive Inference Optimizer | planned |
| | 7. Reliability engine | planned |
| | 8. Runtime controller | planned |
| | 9. Self-optimization | planned |
| D. Product and proof | 10. Gateway and deployment | planned |
| | 11. Mission Control | planned |
| | 12. Benchmark and ablations | planned |
| | 13. Hardening and pitch | planned |

## Quick start

Requirements: macOS or Linux, Python 3.11, [Ollama](https://ollama.com), and a Gemini API key.

```bash
make setup                 # .venv + package with dev extras
make models                # pull local Ollama models
cp .env.example .env       # then set GEMINI_API_KEY
make smoke                 # call every model role, print a metered latency/cost table
make test                  # unit tests (no network)
```

## Repository layout

```
configs/            runtime config, model roles, Inference Policy presets, pricing table
justenough/core/    typed objects, Inference Policy, config, pricing, event bus, logging
justenough/providers/  one provider interface: Ollama (local) and OpenAI-compatible (cloud)
justenough/executor/   meter (every node call -> priced, timed NodeResult)
justenough/storage/    async SQLite (WAL) trace store; Postgres via JE_DATABASE_URL
tests/              unit tests (offline) and integration tests (live providers)
```

## Models and APIs used (disclosure)

| Role | Model | Where | Why |
|---|---|---|---|
| S | Qwen3 1.7B (`qwen3:1.7b`) | Local, Ollama | Fast tier for trivial traffic |
| M (privacy mode) | Qwen3 4B (`qwen3:4b`) | Local, Ollama | `local_only` policy stand-in for M |
| M | `gemini-3.5-flash-lite` | Google Gemini API | Bulk of RAG and moderate reasoning |
| L | `gemini-4-hydrogen` | Google Gemini API | Hardest and highest-risk requests |
| Verifier | to be pinned (different family from M/L) | Gemini API or local | Uncorrelated errors |
| VLM | `gemini-3.5-flash-lite` | Google Gemini API | Images and documents |

Cloud prices are taken from the Gemini API pricing page and recorded with the date they
were checked in [`configs/pricing.yaml`](configs/pricing.yaml). Local models have no bill;
they carry a disclosed **shadow price** (wall-clock seconds x a stated rate) so the planner
never treats local compute as free. Shadow cost is always reported separately from real spend.

## License

MIT
