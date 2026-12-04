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
| | 2. Capability nodes | done |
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
justenough/nodes/      capability nodes: calc, datetime_units, mock_db, rag_hybrid, llm tiers,
                       verifier, claim_check, cache, self_consistency, vlm; catalogue + priors
data/kb/            curated knowledge bases (support, products, health, fintech) + one poisoned doc
justenough/storage/    async SQLite (WAL) trace store; Postgres via JE_DATABASE_URL
tests/              unit tests (offline) and integration tests (live providers)
```

## Capability catalogue (measured priors)

Measured with `make priors` on an Apple M4 MacBook Air (16 GB, fanless, on AC power),
2026-12-05. Cloud latency depends on Gemini load at the time of measurement.

| Node | p50 ms | p95 ms | Mean cost (USD) |
|---|---:|---:|---:|
| calc | 0.0 | 0.0 | 0 |
| datetime_units | 0.1 | 0.1 | 0 |
| mock_db | 0.1 | 0.1 | 0 |
| rag_hybrid (BM25 + MiniLM, RRF) | 2.7 | 2.9 | 0 |
| claim_check (DeBERTa-v3 NLI) | 121.7 | 122.1 | 0 |
| llm_S (qwen3:1.7b) | 154.5 | 179.1 | 0 (shadow 0.000003) |
| llm_M_local (qwen3:4b-instruct) | 230.8 | 231.6 | 0 (shadow 0.000005) |
| llm_M (gemini-3.5-flash-lite) | 1225.3 | 4709.9 | 0.000110 |
| llm_L (gemini-4-hydrogen) | 5992.9 | 49300.6 | 0.001026 |
| verifier (gemma-4-26b-a4b-it) | 4912.5 | 7884.2 | 0 (free tier) |

Node quality checks (in `tests/unit/test_rag_claims.py`, hand-labelled):
retrieval recall@5 is 15/15 (support), 8/8 (health) and 8/8 (fintech); NLI claim checking
gets 11/12 claim/evidence pairs right.

## Models and APIs used (disclosure)

| Role | Model | Where | Why |
|---|---|---|---|
| S | Qwen3 1.7B (`qwen3:1.7b`) | Local, Ollama | Fast tier for trivial traffic |
| M (privacy mode) | Qwen3 4B (`qwen3:4b`) | Local, Ollama | `local_only` policy stand-in for M |
| M | `gemini-3.5-flash-lite` | Google Gemini API | Bulk of RAG and moderate reasoning |
| L | `gemini-4-hydrogen` | Google Gemini API | Hardest and highest-risk requests |
| Verifier | `gemma-4-26b-a4b-it` (Gemma family) | Google Gemini API | Different family from M/L, uncorrelated errors |
| Verifier fallback | Llama 3.2 3B (`llama3.2:3b`) | Local, Ollama | Used when Gemma is unavailable; also the privacy-mode verifier |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Local, CPU | Cache, kNN memory, dense retrieval |
| NLI | `cross-encoder/nli-deberta-v3-small` | Local, CPU | Claim checking |
| VLM | `gemini-3.5-flash-lite` | Google Gemini API | Images and documents |

Cloud prices are taken from the Gemini API pricing page and recorded with the date they
were checked in [`configs/pricing.yaml`](configs/pricing.yaml). Local models have no bill;
they carry a disclosed **shadow price** (wall-clock seconds x a stated rate) so the planner
never treats local compute as free. Shadow cost is always reported separately from real spend.

## License

MIT
