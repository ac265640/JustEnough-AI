# Architecture

<p align="center"><img src="assets/architecture.svg" alt="JustEnough AI architecture: gateway, privacy guard, need estimator, planner, five routes from tools to the full pipeline, reliability fusion, Learn-then-Test gate, repair loop and learning loop" width="100%"/></p>

JustEnough is one Python package ([`justenough/`](../justenough)) behind an OpenAI-compatible
FastAPI gateway. A request is planned, run, scored, gated and, if needed, repaired, and its outcome
is fed back to the learner. The numbered steps match the diagram above.

| Step | What happens | Code |
|---|---|---|
| Policy | The caller's Inference Policy (cost cap, latency cap, target error rate α, privacy level, abstain allowed) arrives as a preset or as `X-JE-*` headers | [`core/policy.py`](../justenough/core/policy.py) |
| 1 · Privacy guard | PII detection (Luhn for cards, Verhoeff for Aadhaar, patterns) can only make the policy stricter, for example force on-device routes | [`estimator/privacy.py`](../justenough/estimator/privacy.py) |
| 2 · Need estimator | MiniLM embedding, PCA, kNN memory of past outcomes, one LightGBM head per route, isotonic calibration: P(success) for every route in about 4 ms | [`estimator/`](../justenough/estimator) |
| 3 · Planner | Picks the route that maximises `p·V(risk) − λc·cost − λl·latency + (1−p)·catch·rescue` under hard caps, and compiles it to a DAG | [`planner/`](../justenough/planner) |
| 4 · Runner | Runs the DAG asynchronously (tools ∥ retrieval ∥ model ∥ verifier) with a budget governor, circuit breakers and provider failover | [`executor/`](../justenough/executor), [`nodes/`](../justenough/nodes) |
| 5 · Reliability fusion | Turns run signals (logprobs, verifier verdict, NLI claim support, self-consistency, retrieval scores, hedging) into one calibrated P(correct) | [`reliability/fusion.py`](../justenough/reliability/fusion.py) |
| 6 · Learn-then-Test gate | Releases the answer only if P(correct) ≥ τ(α), with τ certified on held-out data; says so when α cannot be certified | [`controller/gate.py`](../justenough/controller/gate.py) |
| 7 · Diagnose and repair | Names what is weak (truncated, unsupported claims, weak or untrusted evidence, verifier rejection, reasoning) and buys the cheapest fix at the margin | [`controller/diagnoser.py`](../justenough/controller/diagnoser.py) |
| 8 · Learning | Thompson bandit, kNN memory, Page-Hinkley drift detection, a rolling calibrator, shadow audits and a certified answer cache | [`learning/`](../justenough/learning), [`nodes/cache.py`](../justenough/nodes/cache.py) |

## System

```mermaid
flowchart LR
  user([Judge, developer or any OpenAI client])
  subgraph Vercel["Vercel"]
    web["Landing page<br/>index.html"]
    console["Mission Control console<br/>/app · React + React Flow"]
    nli["NLI claim checker<br/>DeBERTa-v3 int8 ONNX · Python function"]
  end
  subgraph Render["Render · free plan, 512 MB"]
    gw["Gateway · FastAPI<br/>/v1/chat/completions · SSE events · traces"]
    eng["Engine<br/>estimator · planner · runner · gate · repair · learner"]
    db[("SQLite<br/>traces · outcomes · answer cache")]
    gw --> eng --> db
  end
  subgraph Providers["Free-tier model providers"]
    groq["Groq<br/>GPT-OSS 120B · Qwen"]
    gem["Gemini API<br/>Gemma 4 26B / 31B · Flash-Lite"]
    coh["Cohere<br/>Command A verifier"]
  end
  user --> web --> console
  user -. "base_url" .-> gw
  console -- "fetch + SSE" --> gw
  eng --> groq & gem & coh
  eng -- "claim pairs" --> nli
```

On the laptop build that was benchmarked, the small models (Qwen3 1.7B, Qwen3 4B, Llama 3.2 3B) run
on Ollama and the NLI checker runs in process; [deployment.md](deployment.md) lists every difference.

## One request, end to end

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant G as Gateway
  participant P as Estimator + planner
  participant R as Runner
  participant Q as Gate
  participant L as Learner
  C->>G: POST /v1/chat/completions + X-JE-Policy, X-JE-Alpha
  G->>P: privacy guard, then P(success) for every route
  P-->>G: cheapest route that clears the policy (≈0.1 ms to plan)
  G->>R: run the compiled DAG
  R-->>Q: answer + signals → calibrated P(correct)
  alt P(correct) ≥ τ(α)
    Q-->>C: answer, with route, p_correct, cost, trace id
  else below τ
    Q->>R: diagnose, buy the cheapest repair, rerun only what is weak
    R-->>Q: repaired answer
    Q-->>C: answer, marked certified or not, or an honest abstain
  end
  C->>G: POST /v1/feedback (optional)
  G->>L: outcome updates bandit, memory, drift and calibration
```

## Components

| Component | Where | What it does |
|---|---|---|
| Inference Policy | [`core/policy.py`](../justenough/core/policy.py), [`configs/default.yaml`](../configs/default.yaml) | presets `economy`, `balanced`, `strict`, `speed`, `private`; overrides by header |
| Capability nodes | [`justenough/nodes/`](../justenough/nodes/) | calc (AST + SymPy), date/units, typed mock DB, hybrid RAG (BM25 + MiniLM, RRF), LLM tiers, verifier, NLI claim check, cache, self-consistency, VLM |
| Templates T0–T11 | [`justenough/planner/templates.py`](../justenough/planner/templates.py) | cache, tool → small, small, medium, RAG + medium, medium + thinking, self-consistency, strong, RAG + strong + verify + claims, compound tool ∥ RAG → strong |
| Need estimator | [`justenough/estimator/`](../justenough/estimator/) | features, MiniLM/PCA, kNN memory, LightGBM heads, isotonic, `pred_contrib` explanations; PII detection (Luhn, Verhoeff) |
| Optimizer | [`justenough/planner/optimizer.py`](../justenough/planner/optimizer.py) | `p·V(risk) − λc·cost − λl·latency + (1−p)·catch·rescue`, hard caps, what-if replanning |
| Reliability | [`justenough/reliability/fusion.py`](../justenough/reliability/fusion.py) | signals → logistic fusion → isotonic; ECE, Brier, reliability curves |
| Controller | [`justenough/controller/`](../justenough/controller/) | LTT gate, diagnoser, MarginalCompute repair selection, replan log |
| Learning | [`justenough/learning/`](../justenough/learning/) | 8 × 6 Thompson bandit, Page-Hinkley drift, rolling calibrator, shadow audits |
| Runtime | [`justenough/executor/`](../justenough/executor/) | async DAG runner, budget governor, circuit breakers, fault injection, self-healing |
| Gateway | [`justenough/gateway/app.py`](../justenough/gateway/app.py) | `/v1/chat/completions` (gate-before-token SSE), models, feedback, traces, replay, events, status, metrics |
| Mission Control | [`frontend/`](../frontend/) | Command Center, Benchmark Arena, Self-Optimization & Ops |

## Routes (graph templates)

| Route | Graph | Typical use |
|---|---|---|
| T0 | certified answer cache | a repeat of a question already answered and certified |
| T1 · T1d · T1db | calculator · dates and units · typed database API, then the small model writes the reply | arithmetic, GST, dates, record lookups |
| T2 | small model | short facts |
| T2h | small model, with retrieval running in parallel as a hedge | a grounded repair is ready if the gate rejects |
| T3 | medium model | general questions |
| T4 | retrieval + medium model | questions over a knowledge base |
| T5 | medium model with thinking | multi-step reasoning |
| T6 | adaptive self-consistency on the medium model | numeric answers that benefit from voting |
| T7 | strong model | hard questions |
| T8 | retrieval + strong model + verifier + NLI claim check | high-risk, grounded answers (the "maximum" pipeline) |
| T11 | compound: calculator ∥ retrieval → strong model → verifier | a policy fact and a calculation in one question |

## Models and providers

| Role | Model | Where |
|---|---|---|
| S | `qwen3:1.7b` | local, Ollama |
| M_local (privacy mode) | `qwen3:4b-instruct` | local, Ollama |
| M | `gemma-4-26b-a4b-it` | Gemini API free tier, two Google projects with keys rotated |
| L | `openai/gpt-oss-120b` | Groq free plan |
| verifier | `command-a-03-2025` (Cohere family, unlike M and L) | Cohere trial key |
| verifier_local | `llama3.2:3b` | local, Ollama |
| VLM | `gemini-3.5-flash-lite`, then Gemma 4 26B and 31B (the benchmark ran Gemma 4 26B first) | Gemini API free tier |
| embeddings / NLI | `all-MiniLM-L6-v2` / `nli-deberta-v3-small` | local, CPU |

Every cloud role is a failover chain across free providers that ends on a local model (for
example L: gpt-oss-120b → Gemma 4 31B → Gemini hydrogen → M). A spent daily quota (HTTP 429)
moves to the next link at once; calls are paced per model to stay under free-tier rate limits.
Full list with licences: [disclosure.md](disclosure.md).

Cost and latency accounting are explained in [results.md](results.md#cost-accounting).
