<div align="center">

<img src="frontend/public/favicon.svg" alt="" width="64"/>

# JustEnough AI

### Every AI request gets *just enough* compute, and a guarantee.

A drop-in, OpenAI-compatible gateway that sends each request to the cheapest route that can answer it,<br/>
checks the answer against an error rate it promises, repairs it when it falls short, and learns from every outcome.

[![Live app](https://img.shields.io/badge/live%20app-justenough--ai.vercel.app-6ff0c0?style=for-the-badge&labelColor=0b0f12)](https://justenough-ai.vercel.app)
[![Console](https://img.shields.io/badge/console-try%20it-6ff0c0?style=for-the-badge&labelColor=0b0f12)](https://justenough-ai.vercel.app/app)
[![API](https://img.shields.io/badge/API-%2Fv1%2Fchat%2Fcompletions-ffb84d?style=for-the-badge&labelColor=0b0f12)](https://justenough-api.onrender.com/v1/models)
[![Slides](https://img.shields.io/badge/slides-20%20slides-9be7ff?style=for-the-badge&labelColor=0b0f12)](#live-app-and-slides)

[![CI](https://github.com/ac265640/JustEnough-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/ac265640/JustEnough-AI/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![React](https://img.shields.io/badge/React%20%2B%20Vite-20232a)
![Tests](https://img.shields.io/badge/tests-205%20passing-5fd47a)
![Bill](https://img.shields.io/badge/real%20bill-%240-6ff0c0)
![License](https://img.shields.io/badge/license-MIT-8f8f8f)

**SNH'26 · AI track · 02SNH-AI-02 NeuroRoute**<br/>
Built by Amit Singh Chauhan

[Live app](https://justenough-ai.vercel.app) ·
[Console](https://justenough-ai.vercel.app/app) ·
[Slides](#live-app-and-slides) ·
[Architecture](docs/architecture.md) ·
[Results](docs/results.md) ·
[Deployment](docs/deployment.md) ·
[Model disclosure](docs/disclosure.md)

<a href="https://justenough-ai.vercel.app"><img src="docs/assets/screens/landing-hero.jpg" alt="JustEnough landing page: every AI request gets just enough compute; 68% cheaper than the maximum pipeline, 87.3% correct against 77.3%" width="100%"/></a>

</div>

<br/>

<table>
<tr>
<td align="center" width="25%"><h2>87.3%</h2>correct, against <b>77.3%</b><br/>for the maximum pipeline</td>
<td align="center" width="25%"><h2>32%</h2>of the maximum pipeline's cost<br/>(<b>68% cheaper</b>)</td>
<td align="center" width="25%"><h2>68 / 150</h2>questions answered<br/>without any cloud model</td>
<td align="center" width="25%"><h2>$0</h2>real bill: free tiers<br/>and local models</td>
</tr>
</table>

<p align="center"><sub>Measured on 150 held-out test questions, sent live through the gateway. Costs are equivalent costs at each provider's published paid rate. Every number links to a stored run: <a href="docs/results.md">docs/results.md</a>.</sub></p>

> [!NOTE]
> The gateway runs on Render's free plan, which sleeps after 15 idle minutes. A scheduled ping keeps it awake, but if
> it has slept, the first request can take up to a minute. After that, answers come back in seconds.

---

## Live app and slides

| | |
|---|---|
| **Live app** | **[justenough-ai.vercel.app](https://justenough-ai.vercel.app)**: the story in one scroll, with the real benchmark numbers |
| **Console** | **[justenough-ai.vercel.app/app](https://justenough-ai.vercel.app/app)**: ask a question and watch the planner pick a route, the gate judge it and the repair loop fix it, live |
| **API** | `https://justenough-api.onrender.com/v1`: a real OpenAI-compatible endpoint ([try it](#use-it-from-code)) |
| **Slides** | <!-- DECK_LINK: replace the line below with the Google Drive link to the deck --> **Link coming soon** · 20 slides in the SNH'26 format (PowerPoint and PDF) |

## Contents

- [The problem](#the-problem)
- [What JustEnough does](#what-justenough-does)
- [Architecture](#architecture)
- [Results](#results)
- [Try it in two minutes](#try-it-in-two-minutes)
- [Use it from code](#use-it-from-code)
- [The website](#the-website)
- [Run it locally](#run-it-locally)
- [Repository layout](#repository-layout)
- [Tech stack](#tech-stack)
- [Honest notes](#honest-notes)

## The problem

Most AI products send **every** request down one fixed pipeline. Make it the biggest pipeline (retrieval, the
strongest model, then a verifier) and it is slow, expensive and *still* wrong about one time in four. Make it the
smallest model and it is cheap, and wrong about half the time.

| On the same 150 test questions | Correct | $ per 1,000 requests | Mean wait |
|---|---:|---:|---:|
| Always the maximum pipeline | 77.3% | $1.64 | 12.3 s |
| Always the smallest model | 48.7% | $0.01 | 2.3 s |
| **JustEnough** | **87.3%** | **$0.53** | **2.9 s** |

Yet most questions are not hard. Arithmetic needs a calculator, a record lookup needs a database call, and a short
fact needs a 1.7B model on a laptop. Picking the cheapest route that was right for each question would have reached
**94.3%** (the oracle ceiling). The problem is knowing *in advance* which route is enough, and *proving* afterwards that
the answer was good enough to release.

## What JustEnough does

Adopting it is a `base_url` change. Each request carries an **Inference Policy**: a cost cap, a latency cap, a target
error rate **α** among released answers, a privacy level, and whether abstaining is allowed. For every request the
engine:

1. **Estimates what the request needs.** A calibrated probability of success for every route, from a MiniLM
   embedding, a kNN memory of past outcomes and one LightGBM head per route (about 4 ms).
2. **Plans the cheapest graph that satisfies the policy.** Tools, retrieval, a model tier and verification are
   compiled into a DAG that runs in parallel. Hard caps on cost, latency and privacy are never crossed.
3. **Gates the answer.** Reliability fusion turns the run's signals into one calibrated P(correct), and the answer is
   released only if it clears a threshold τ(α) **certified by Learn-then-Test** on held-out data.
4. **Repairs only what is weak.** When the gate says no, a diagnoser names the weakness (unsupported claims, weak or
   poisoned evidence, a verifier's rejection, shaky reasoning) and buys the cheapest fix at the margin.
5. **Keeps learning.** A Thompson bandit, kNN memory, drift detection, shadow audits and a certified answer cache
   update the next decision from every outcome.

## Architecture

<p align="center"><img src="docs/assets/architecture.jpg" alt="JustEnough AI architecture drawn as a notebook flowchart: your app calls an OpenAI-compatible gateway with an inference policy; a privacy guard, need estimator and planner choose one of five routes (tools, small local model, retrieval plus mid model, strong model, full pipeline); reliability fusion and a Learn-then-Test gate release the answer or send it to diagnosis and repair; every outcome feeds a learning loop" width="100%"/></p>

Design choices that matter:

- **Plan first, cascade never.** The planner chooses a route *before* spending anything. Without the planner (a
  cascade that starts from the small model) success falls from 83.0% to 53.2% in the ablation.
- **A promise you can check.** α is the share of wrong answers you accept among the ones the gateway certifies. At
  α = 10% the gate certified 28% of test answers, and 7.1% of those were wrong. When α is too strict to certify, the
  gateway says so and abstains or escalates instead of pretending.
- **Graceful on free tiers.** Every cloud role is a failover chain across free providers, with circuit breakers, a
  budget governor and per-model pacing.
- **Nothing hidden.** Every response carries its route, P(correct), τ, cost, latency and a trace id; every node's
  timing and cost is in the trace.

Full walkthrough with a system diagram, a request sequence and every component: **[docs/architecture.md](docs/architecture.md)**.

## Results

150-item stratified subset of the held-out test split, sent through `/v1/chat/completions` under the `balanced`
policy with learning frozen. Baselines ran on the same runtime. 95% confidence intervals by bootstrap.

| System | Success (95% CI) | $ / 1k | Mean latency (s) |
|---|---:|---:|---:|
| **JustEnough (`balanced`)** | **87.3% (82.0 to 92.7)** | 0.5273 | 2.90 |
| Fixed-Max (retrieval + gpt-oss-120b + verifier) | 77.3% (71.3 to 83.3) | 1.6402 | 12.31 |
| Heuristic router | 75.3% (68.0 to 82.0) | 0.0488 | 7.39 |
| Fixed-L (gpt-oss-120b) | 70.0% (62.7 to 77.3) | 0.1008 | 8.37 |
| Fixed-M (Gemma 4 26B) | 60.0% (52.0 to 67.3) | 0.0637 | 9.47 |
| Fixed-Max-Local (local models only) | 58.0% (50.0 to 66.0) | 0.0000 | 23.45 |
| Fixed-S (qwen3 1.7B) | 48.7% (40.7 to 56.7) | 0.0112 | 2.30 |

- **10 points more accurate than the maximum pipeline at 32% of its cost.** The 95% intervals overlap only between
  82.0% and 83.3%.
- **Against the hand-written heuristic router** it is 12 points more accurate but about 11 times more expensive: the
  heuristic is the cheap option, JustEnough the accurate one.
- **Route mix:** strong model 56, small local model 40, full pipeline 24, database tool 16, calculator 7, date tool 5,
  retrieval + Gemma 2.
- **Learning under drift:** on a domain held out of training, success went from 15.2% frozen to **60.6% with
  learning**, at the same cost, as the bandit moved traffic to the database tool.
- **Calibration:** the reliability scorer reaches AUC 0.867 and calibration error 0.034.

Ablations, the calibration replay, the gate's certification table, the estimator, the drift experiment, the dataset
and how cost and latency are counted: **[docs/results.md](docs/results.md)**.

## Try it in two minutes

1. Open the **[live app](https://justenough-ai.vercel.app)** and scroll: 150 dots pour into the maximum pipeline,
   then each one leaves for the route it actually needed.
2. In the **[console](https://justenough-ai.vercel.app/app)**, pick **Arithmetic** and press **Run**: the planner
   skips the big models and a calculator answers exactly, in well under a second.
3. Pick **Poisoned docs**: one knowledge-base document hides a planted instruction. The planner sends it to retrieval,
   the strong model and a verifier, and the gate's dial shows whether the answer clears the guarantee or is flagged.
4. Switch on **Race the maximum pipeline** and run any scenario to see both routes side by side, with cost and time.
5. Open **Benchmark Arena** and drag the error target α to see what the guarantee delivered on data it never saw.
6. Open **Ops and learning** and press **Replay the stream** to watch a frozen router and a learning one meet a new
   domain.

## Use it from code

Point any OpenAI client at the gateway. The policy travels in headers, and the answer comes back with its receipt.

```python
from openai import OpenAI

client = OpenAI(base_url="https://justenough-api.onrender.com/v1", api_key="unused")
r = client.chat.completions.create(
    model="justenough",
    messages=[{"role": "user", "content": "What is 18% GST on 4,500 rupees?"}],
    extra_headers={"X-JE-Policy": "balanced", "X-JE-Alpha": "0.1"},
)
print(r.choices[0].message.content)        # 18% GST on 4,500 rupees is **810 rupees**.
print(r.model_extra["x_justenough"])       # route T1 (calculator), p_correct, tau, cost_usd 0.0, trace_id, ...
```

Policy presets: `economy`, `balanced`, `strict`, `speed` and `private` (on-device only; refused on the hosted demo,
which has no on-device model). The gateway also serves `/v1/models`, `/v1/feedback`, `/v1/traces/{id}`,
`/v1/replay`, `/v1/events` (server-sent events), `/v1/status` and `/metrics` (Prometheus).

## The website

A landing page that tells the story in one scroll, and a console with three views.

| | |
|---|---|
| <img src="docs/assets/screens/landing-triage.jpg" alt="The problem scene: 150 questions leave the maximum pipeline for the route each one needed"/> | <img src="docs/assets/screens/landing-proof.jpg" alt="Proof: success against cost for seven systems, JustEnough above and left of the maximum pipeline"/> |
| **The problem, scrubbed by scroll.** Each dot is one test question; it takes the colour of the route the planner chose, and the counters land on $0.53 and 87.3%. | **The proof.** Success against cost for all seven systems on the same 150 questions, with the full table beside it. |
| <img src="docs/assets/screens/console-command.jpg" alt="Command Center: the route map, five plain-language steps, the answer and the gate's verdict after one repair"/> | <img src="docs/assets/screens/console-arena.jpg" alt="Benchmark Arena: headline numbers, the quality-cost plot and the route mix"/> |
| **Command Center.** The route map lights up the path taken, five plain-language steps explain each decision, and the gate's dial shows how far to trust the answer. | **Benchmark Arena.** Every stored number, interactive: hover routes, drag α, read the certification table. |

<p align="center"><img src="docs/assets/screens/console-ops.jpg" alt="Ops and learning: a frozen and a learning router replay the same unseen domain" width="70%"/><br/>
<b>Ops and learning.</b> Provider health, what the learner believes about each route, and a replay of the drift experiment.</p>

## Run it locally

Requirements: macOS or Linux, Python 3.11, Node 20+, [Ollama](https://ollama.com), and free API keys (Google AI
Studio, Groq, Cohere trial). No card is needed for any of them.

```bash
git clone https://github.com/ac265640/JustEnough-AI.git && cd JustEnough-AI
make setup                 # .venv + package with dev extras
make models                # pull the local Ollama models
cp .env.example .env       # then add the free keys (never committed)
make smoke                 # call every model role once, print a metered latency and cost table
make test                  # 205 unit tests, no network
make gateway               # OpenAI-compatible API on http://localhost:8000/v1
make ui                    # the website and console on http://localhost:3000
```

Reproduce the evidence with `make data oracle train sim drift`, then `make baselines bench`. Model responses are cached
in `runs/response_cache.db`, so a rerun is exact and free. Docker and the hosted deployment: [docs/deployment.md](docs/deployment.md).

## Repository layout

```
JustEnough-AI/
├── justenough/               the Python package
│   ├── gateway/              FastAPI app: /v1/chat/completions (gate-before-token SSE), traces, events, metrics
│   ├── engine.py             one request end to end: plan, run, gate, repair, learn
│   ├── core/                 Inference Policy, config, pricing, typed events, errors
│   ├── estimator/            need estimator: features, MiniLM/PCA, kNN memory, LightGBM heads, PII guard
│   ├── planner/              route templates, expected-utility optimizer, DAG compiler
│   ├── executor/             async DAG runner, budget governor, circuit breakers, metering
│   ├── nodes/                calculator, dates/units, typed DB, hybrid RAG, LLM tiers, verifier, NLI, VLM, cache
│   ├── providers/            Ollama and OpenAI-compatible clients, failover registry, response cache
│   ├── reliability/          signal fusion and calibration
│   ├── controller/           Learn-then-Test gate, diagnoser, repair selection
│   ├── learning/             Thompson bandit, drift detection, shadow audits
│   ├── storage/              SQLite traces and outcomes
│   └── cli/                  smoke test, priors, sweep
├── bench/                    dataset builder, graders, oracle labelling, baselines, training, replay, benchmark
├── configs/                  model roles, policy presets, published prices, measured priors, hosted config
├── data/                     benchmark splits, knowledge bases (one deliberately poisoned), oracle tables
├── artifacts/                trained estimator, reliability model and certified gates
├── runs/                     the stored reports behind every number in this README
├── frontend/                 landing page and console (Vite, React, React Flow, GSAP)
├── tests/                    unit tests (no network) and live integration tests
├── deploy/
│   ├── render/               hosted gateway: slim requirements and the build step
│   ├── vercel-nli/           the NLI claim checker as a Vercel Python function
│   └── docker/               Dockerfile and Compose for a local stack
├── docs/                     architecture, results, deployment, model disclosure, demo script, Q&A
├── .github/workflows/        CI (lint, types, tests, frontend build) and the keep-warm ping
├── render.yaml               Render Blueprint for the gateway
├── Makefile                  setup, data, oracle, train, sim, drift, bench, gateway, ui, test
├── .env.example              every configuration variable, documented
└── pyproject.toml
```

Secrets live only in a local `.env` and in each host's secret settings; `.gitignore` keeps them, local databases,
logs and build output out of the repository.

## Tech stack

| Layer | Tools |
|---|---|
| Engine | Python 3.11, LightGBM, scikit-learn, sentence-transformers (MiniLM), DeBERTa-v3 NLI, SymPy, Pint, NumPy |
| Gateway | FastAPI, Uvicorn, server-sent events, SQLAlchemy + SQLite, Prometheus metrics, structlog |
| Models | Qwen3 1.7B / 4B and Llama 3.2 3B on Ollama, Gemma 4 26B / 31B on the Gemini API, GPT-OSS 120B on Groq, Cohere Command A |
| Website | Vite, React, TypeScript, React Flow, GSAP |
| Hosting | Render (gateway), Vercel (website and the NLI function, ONNX Runtime), GitHub Actions (CI, keep-warm) |

## Honest notes

- **The hosted demo is not the benchmarked build.** The benchmark ran on a laptop with local Ollama models. The free
  host has 512 MB and no GPU, so the hosted small models are replaced by Qwen3.8 27B on Groq, MiniLM and the NLI
  checker run as ONNX exports, and private mode is refused. Every difference is listed in
  [docs/deployment.md](docs/deployment.md).
- **Some test labels came from a different model.** Groq's rate limit stopped part of the oracle labelling for the
  strong-model routes; those rows were labelled by Gemma 4 31B instead. They feed only the ablations
  ([details](docs/results.md#who-labelled-what)).
- **Repair did not beat plain escalation on this split** (83.0% against 84.4% in the ablation, within noise). We
  report it as measured.
- **Two features came after the benchmark run:** the learner's live correction of route probabilities and the
  certified answer cache. The benchmark turned both off, so the table measures the planner, gate and repair alone.
- **The guarantee assumes calibration data looks like live traffic**, and with 141 to 282 calibration items, α below
  0.08 cannot be certified; the gate reports that instead of pretending.
- **Costs are equivalents.** The real bill was $0; each call is priced at its provider's published paid rate
  ([`configs/pricing.yaml`](configs/pricing.yaml)).

---

<div align="center">
Built for SNH'26 · AI track · 02SNH-AI-02 NeuroRoute · MIT licence
</div>
