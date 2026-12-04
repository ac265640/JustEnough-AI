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
| | 3. Graph runtime and self-healing | done |
| B. Evidence base | 4. Dataset, harness, baselines and oracle labels | in progress |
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
justenough/planner/    graph templates T0-T11, clause splitter, compiler (privacy rewrite, vision prefix, modifiers, cost/latency estimate)
justenough/executor/   async DAG runner, budget governor, circuit breakers, fault injection, self-healing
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

## Graph runtime

A request runs as a compiled DAG. Nodes in the same topological layer run concurrently;
the whole graph runs under the policy's latency deadline. The budget governor skips nodes
that would break the cost or latency cap before they launch. Each cloud provider sits behind
a circuit breaker. Under `local_only` privacy, cloud nodes are rewritten to local ones and
cloud roles are removed from every failover chain.

**Self-healing.** When a required node fails after provider failover, the runner replans that
node only (`llm_L -> llm_M -> llm_M_local`, `sc_M -> llm_M`, `llm_S -> llm_M_local`) and keeps
every upstream result that already succeeded. A generator whose tool input failed answers
directly instead. Each repair is recorded on the trace and emitted as a `node_healed` event.

```bash
python -m justenough.cli.run --template T8 --policy strict --kb health "Is it safe to take ibuprofen with warfarin?"
python -m justenough.cli.run --template T7 --fault gemini:fail "Why is the sky blue?"   # outage drill
make sweep                                                                            # every template, live
```

Live sweep on 2026-12-05 (`make sweep`, real Gemini + Ollama): 13 of 14 runs answered. The
injected Gemini outage completed on the local model. One image run failed after two heal
attempts during a Gemini error burst; the same request succeeded when re-run on its own.

| Template | Policy | Status | ms | Real cost $ |
|---|---|---|---:|---:|
| T1 calc then S | balanced | ok | 244 | 0 |
| T1d date/units then S | balanced | ok | 90 | 0 |
| T1db mock DB then S | balanced | ok | 332 | 0 |
| T2 small direct | balanced | ok | 466 | 0 |
| T2h small, hedged with retrieval | balanced | ok | 265 | 0 |
| T3 medium direct | balanced | ok | 1333 | 0.000114 |
| T4 RAG + medium | balanced | ok | 1725 | 0.000323 |
| T5 medium + thinking | balanced | ok | 4909 | 0.000453 |
| T6 medium self-consistency | balanced | ok | 5727 | 0.000201 |
| T7 strong direct | strict | ok (1 failover) | 7675 | 0.000558 |
| T8 RAG + strong + verify + claims | strict | ok (1 failover) | 11190 | 0.000237 |
| T11 compound: calc ∥ RAG -> strong -> verify | strict | ok (1 failover) | 19990 | 0.000292 |
| T4 + invoice image (VLM prefix) | balanced | failed (2 heals) | 7908 | 0.000958 |
| T7 with injected Gemini outage | balanced | ok (failover to local) | 3224 | 0 |

## Evidence base (benchmark, graders, oracle labels)

`make data` builds a 1,000-item benchmark in eight slices, split by a fixed
seed into **train 400 / cal 300 / test 300**. `data/splits/MANIFEST.json`
records a SHA-256 hash per split; the leak check finds no item whose input and
reference both repeat across splits.

| Slice | Items | Source | Grader |
|---|---:|---|---|
| trivial | 120 | project-authored trivia | alias |
| tool_math | 120 | arithmetic, GST, unit and date questions, references computed in code | numeric / exact |
| multistep_math | 130 | GSM8K | numeric |
| knowledge_mcq | 150 | MMLU | mcq |
| grounded_qa | 180 | project knowledge bases + SQuAD v2 (including unanswerable) | alias / squad_f1 / unanswerable |
| high_risk | 130 | KB policy questions, finance calculations, MedMCQA | alias / numeric / mcq |
| vision | 60 | synthetic invoices (totals, GST, dates) | numeric / exact |
| mock_db | 110 | order, account and catalogue lookups over the mock database | exact / numeric |

**Graders are deterministic** (`bench/graders.py`, unit-tested): no LLM judge
touches any headline number.

**Harness** (`bench/harness.py`). Every call goes through the same runtime,
meter and trace as production. A persistent response cache
(`runs/response_cache.db`) stores each model response with its original
tokens, cost and latency, so reruns are free and exact. Latency is the
replayed critical path of the plan's DAG.

**Oracle labels** (`make oracle`). Every feasible template runs on every
train and cal item, with failover and healing switched off so each label
reflects that template alone. The resulting counterfactual table
(`data/oracle/`) trains the need estimator, the optimizer's success heads,
confidence fusion, the gate replay and the bandit warm start. Rows are never
dropped: a provider failure after three attempts is stored as
`provider_error`.

**Baselines** (`make baselines`, test split only): Fixed-S, Fixed-M, Fixed-L,
Fixed-Max (retrieve + L + verifier + claim check), Fixed-Max-Local and a
hand-written keyword router.

> Status: local and mid-tier labels are being collected. Labels for the
> `gemini-4-hydrogen` (L) templates are pending a paid Gemini tier: the free
> tier allows 20 requests per day for that model.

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

The full list of models, APIs, datasets and licences is in [`docs/disclosure.md`](docs/disclosure.md).

## License

MIT
