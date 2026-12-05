# JustEnough AI

**Adaptive inference that spends just enough compute on every request, and proves it.**

JustEnough AI is an adaptive inference engine delivered as a drop-in, OpenAI-compatible
gateway. Each caller attaches an **Inference Policy** to its requests: a cost cap, a latency
cap, a target error rate `alpha` among released answers, a privacy level, and whether
abstaining is allowed. For every request the engine:

1. **estimates what the request needs** (a calibrated success probability for every graph template),
2. **plans the cheapest graph that satisfies the policy** (tools, retrieval, a model tier, verification),
3. **gates the answer** with a calibrated reliability score whose threshold is certified by Learn-then-Test,
4. **repairs only what is weak** when the gate says no (diagnosis-driven, priced at the margin), and
5. **keeps learning** from outcomes (bandit, kNN memory, drift detection, shadow audits).

Adoption is a `base_url` change. The whole stack runs on **free tiers** (local Ollama models,
Gemma on the Gemini API, gpt-oss on Groq, a Cohere verifier); the real bill is $0, and every
cost figure below is an *equivalent cost* at published paid rates (see [Cost accounting](#cost-accounting)).

Every number in this README comes from a stored run under `runs/` or `data/oracle/`.

**Live demo:** [justenough-ai.vercel.app](https://justenough-ai.vercel.app) (console at
[/app](https://justenough-ai.vercel.app/app)); API at `https://justenough-api.onrender.com/v1`.
It is a hosted variant, not the system the benchmark measured: see [Hosted demo](#hosted-demo).

## Hosted demo

The benchmark ran the laptop build (`configs/default.yaml`: Ollama models on an M-series Mac,
PyTorch for MiniLM and the NLI checker). No free host without a card has room for that, so the
public demo runs a variant on Render's free plan (512 MB, no GPU) and Vercel:

| Part | Laptop build (benchmarked) | Hosted demo |
|---|---|---|
| S, M_local, verifier_local | `qwen3:1.7b`, `qwen3:4b-instruct`, `llama3.2:3b` on Ollama | `qwen/qwen3.8-27b` on Groq (same family as Qwen3, larger); no logprobs, so those reliability signals are missing |
| Privacy mode (`local_only`) | served on the laptop | refused with HTTP 422: there is no on-device model |
| MiniLM embeddings | PyTorch | ONNX Runtime, the model's own ONNX export: vectors match to 2e-7 |
| DeBERTa-v3 NLI claim check | PyTorch, in process | its int8 ONNX export in a Vercel function ([`deploy/vercel-nli`](deploy/vercel-nli)): probabilities within 0.03 of PyTorch, same labels on our check pairs |
| Everything else | | identical: planner, estimator, gate, repair, learner, cache, cloud roles, prices |

The planner keeps the priors measured on the laptop, so it routes as the benchmarked system does;
the hosted S tier is metered at Groq's published rate ($0.80 / $4.00 per million tokens), not as
free local compute. The free server sleeps after 15 idle minutes (a scheduled ping keeps it awake;
the first request after a sleep takes about a minute). Deploy files: [`render.yaml`](render.yaml),
[`configs/render.yaml`](configs/render.yaml), [`requirements-render.txt`](requirements-render.txt),
[`frontend/vercel.json`](frontend/vercel.json). No number in this README comes from the hosted demo.

## Results

### Final benchmark (test split, live through the gateway)

See [`runs/bench/final.md`](runs/bench/final.md). The table is written by `make bench`.

<!-- FINAL_BENCH -->
150-item stratified subset of the held-out test split (`JE_TEST_SUBSET=150`), sent through the
gateway's `/v1/chat/completions` under the `balanced` policy with learning frozen. Baselines ran
on the same runtime. 95% confidence intervals by bootstrap over items. Cost is equivalent cost
per 1,000 requests at paid rates (the real bill was $0).

| System | Success (95% CI) | $ / 1k | Mean latency (s) | p95 (s) |
|---|---:|---:|---:|---:|
| **JustEnough (`balanced`)** | **87.3% (82.0 to 92.7)** | 0.5273 | 2.90 | 22.76 |
| Fixed-Max (retrieval + gpt-oss-120b + verifier) | 77.3% (71.3 to 83.3) | 1.6402 | 12.31 | 44.85 |
| Heuristic router | 75.3% (68.0 to 82.0) | 0.0488 | 7.39 | 22.98 |
| Fixed-L (gpt-oss-120b) | 70.0% (62.7 to 77.3) | 0.1008 | 8.37 | 35.93 |
| Fixed-M (Gemma 4 26B) | 60.0% (52.0 to 67.3) | 0.0637 | 9.47 | 22.89 |
| Fixed-Max-Local (local models only) | 58.0% (50.0 to 66.0) | 0.0000 | 23.45 | 85.85 |
| Fixed-S (qwen3 1.7B) | 48.7% (40.7 to 56.7) | 0.0112 | 2.30 | 22.49 |

* JustEnough is **10 points more accurate than the maximum pipeline at 32% of its cost** (the
  95% intervals overlap only between 82.0% and 83.3%). Against the hand-written heuristic
  router it is 12 points more accurate but about 11 times more expensive: the heuristic is the
  cheap option, JustEnough the accurate one.
* The gate certified 28.0% of answers at α = 0.10; 7.1% of those were wrong (target ≤ 10%).
  Mean repairs per request: 0.09. Route mix: T7 56, T2 40, T8 24, T1db 16, T1 7, T1d 5, T4 2.
* JustEnough's latency is the sum of every node's recorded service time, so parallel branches
  count twice: an upper bound on the critical path the baselines report, never a flattering one.
* Two live runs over the same items gave 86.0% and 87.3%: calls not already in the response cache
  were made live, and sampling differs. The table is the second run.
* The live gateway now does two things the benchmark run did not: it corrects the estimator's
  route probabilities with the learner's live outcomes, and it answers a repeat question from the
  certified answer cache (route T0). `bench/run_bench.py` turns both off (`learner.enabled = False`,
  `cache_enabled = False`), so the table above measures the planner, gate and repair alone. Neither
  addition has been benchmarked; set `JE_CACHE=0` to run the gateway without the answer cache.
* Two reliability changes also came after the run, for the live demo: a role with a fallback now
  retries a busy endpoint once and, when the request has a deadline, is cut off early enough for
  its fallback to answer; and the VLM role tries Gemini Flash-Lite before Gemma 4 (about 4 s
  against 22 s on the sample invoice). These change which model serves some calls, not the
  numbers above.

**Ablations** (controller replayed on the test oracle rows; 141 of the 150 items have every route labelled):

| Variant | Success | Certified | $ / 1k |
|---|---:|---:|---:|
| Full (planner + gate + repair) | 83.0% | 31.2% | 0.4209 |
| No repair (tier-only escalation) | 84.4% | 33.3% | 0.4425 |
| No planner (cascade from the small model) | 53.2% | 9.9% | 0.0288 |
| No controller (planner's route, no gate) | 80.1% | n/a | 0.3254 |
| Cheapest correct route (oracle ceiling) | 94.3% | n/a | 0.0185 |

Planning is what carries the result (53.2% without it). On this split, diagnosis-driven repair did
not beat plain tier escalation (83.0% vs 84.4%, within noise); we report it as measured.

**Who labelled what.** Test-split oracle labels for T7 and T8 (the gpt-oss-120b routes) hit
Groq's per-minute token limit. Of the 370 T7/T8 rows on the full test split, 88 were labelled by
gpt-oss-120b on Groq; the 130 missing rows
inside the evaluated subset were labelled by **Gemma 4 31B** on the Gemini API instead (122
answered, 8 hit the deadline and count as failures). The list is in `data/oracle/labeller_test_gemma.json`.
These labels feed only the ablations above. In the live runs, failover was on as in production:
when Groq rate-limited, the L role fell back to Gemma 4 31B (9 of 150 Fixed-L and Fixed-Max rows).

### Optimizer against fixed pipelines (offline replay of stored outcomes, cal split)

`make sim` replays the oracle table: each system's choice on each item is scored with the
outcome that route actually produced. 279 of 300 cal items (items whose chosen routes were
all labelled). Cost is equivalent cost per 1,000 requests.

| System | Success | $ / 1k | Mean latency (s) | p95 (s) |
|---|---:|---:|---:|---:|
| Fixed-S (local qwen3 1.7B) | 43.0% | 0.0000 | 1.03 | 3.19 |
| Fixed-M (Gemma 4 26B) | 55.2% | 0.0580 | 8.74 | 22.57 |
| RAG-M (retrieval + Gemma when a KB applies) | 67.0% | 0.0594 | 8.66 | 22.54 |
| Fixed-L (gpt-oss-120b) | 64.9% | 0.0960 | 0.54 | 0.83 |
| Max (RAG + L + Cohere verifier) | 76.0% | 0.7009 | 1.74 | 8.15 |
| Hand-written heuristic router | 71.0% | 0.0417 | 6.28 | 22.50 |
| **JustEnough, `economy`** | 65.6% | 0.0361 | 0.79 | 2.38 |
| **JustEnough, `balanced`** | **77.8%** | 0.3926 | 1.39 | 8.00 |
| **JustEnough, `strict`** | **80.3%** | 0.5867 | 1.69 | 8.04 |
| Oracle (cheapest successful route, upper bound) | 93.5% | 0.0449 | 2.97 | 12.68 |

Under `balanced`, JustEnough beats the max pipeline on success (77.8% vs 76.0%) at 56% of its
cost and lower latency. Under `economy` it matches Fixed-L's success at 38% of its cost and
beats the heuristic router on latency, but not on success (65.6% vs 71.0%); that is a real
trade-off of the economy weights, reported as measured.

### Calibrated gate (Learn-then-Test, delta = 0.1)

Fitted on half the cal split (cal-A), measured on the held-out half (cal-B), by replaying the
full controller (planner, gate, repairs). From [`runs/controller_replay.md`](runs/controller_replay.md):

| Target alpha | tau | Certified | Held-out error among accepted | Coverage |
|---:|---:|---|---:|---:|
| 0.03 / 0.05 / 0.08 | – | no (141 calibration items are too few) | – | 0% |
| 0.10 | 0.900 | yes | 3.8% | 36.9% |
| 0.20 | 0.625 | yes | 13.8% | 92.2% |
| 0.30 | 0.300 | yes | 19.1% | 100% |

When alpha cannot be certified the gate says so and the system abstains or escalates instead
of pretending. Production gates are refitted on all of cal (`artifacts/gates.json`; alpha 0.08
and 0.10 certify at tau 0.90 there).

### Need estimator and reliability engine

* Need estimator (MiniLM + PCA, kNN memory, LightGBM head per template, isotonic):
  weighted mean **AUC 0.819** on cal across nine templates; 0.8 ms per estimate given the
  embedding, 4.3 ms including it ([`runs/estimator_report.md`](runs/estimator_report.md)).
* Reliability fusion + isotonic calibration: **AUC 0.867, ECE 0.034** on cal, against 0.833
  for the estimator prior alone ([`runs/reliability_report.md`](runs/reliability_report.md)).

### Learning under drift

`make drift` holds the `mock_db` domain out of training, then streams it in
([`runs/drift_mock_db.md`](runs/drift_mock_db.md)): success on the new domain is **60.6% with
learning against 15.2% frozen**, at the same equivalent cost ($0.0098 vs $0.0092 per 1k),
because the bandit and kNN memory move traffic from the small model to the typed database
tool within the first window.

## Quick start

Requirements: macOS or Linux, Python 3.11, Node 20+, [Ollama](https://ollama.com), and free
API keys (Google AI Studio, Groq, Cohere trial). No card is needed for any of them.

```bash
make setup                 # .venv + package with dev extras
make models                # pull local Ollama models
cp .env.example .env       # then add the free keys
make smoke                 # call every model role, print a metered latency/cost table
make test                  # unit tests (no network)
make gateway               # OpenAI-compatible API on http://localhost:8000/v1
make ui                    # Mission Control on http://localhost:3000
```

Use it from any OpenAI client:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
r = client.chat.completions.create(
    model="justenough",
    messages=[{"role": "user", "content": "What is 18% GST on 4,500 rupees?"}],
    extra_headers={"X-JE-Policy": "balanced", "X-JE-Alpha": "0.1"},
)
print(r.choices[0].message.content, r.model_extra["x_justenough"]["route"])  # also p_correct, cost, replans
```

Reproduce the evidence: `make data oracle train sim drift` then `make baselines bench`.
Model responses are cached in `runs/response_cache.db`, so a rerun is exact and free.

## How it works

```
request ─► privacy classifier ─► need estimator ─► optimizer ─► compiled DAG ─► runner
              (can only tighten)    (p_success per     (expected      (tools ∥ retrieval
                                     template)          utility,       ∥ model ∥ verifier)
                                                        hard caps)            │
     ◄── answer released ◄── gate: P(correct) ≥ tau(alpha) ◄── reliability fusion
                 │ rejected
                 └─► diagnoser ─► cheapest repair at the margin ─► rerun only what is weak
```

| Component | Where | What it does |
|---|---|---|
| Inference Policy | `justenough/core/policy.py`, `configs/default.yaml` | presets `economy`, `balanced`, `strict`, `speed`, `private`; overrides by header |
| Capability nodes | `justenough/nodes/` | calc (AST + SymPy), date/units, typed mock DB, hybrid RAG (BM25 + MiniLM, RRF), LLM tiers, verifier, NLI claim check, cache, self-consistency, VLM |
| Templates T0–T11 | `justenough/planner/templates.py` | cache, tool → small, small, medium, RAG + medium, medium + thinking, self-consistency, strong, RAG + strong + verify + claims, compound tool ∥ RAG → strong |
| Need estimator | `justenough/estimator/` | features, MiniLM/PCA, kNN memory, LightGBM heads, isotonic, `pred_contrib` explanations; PII detection (Luhn, Verhoeff) |
| Optimizer | `justenough/planner/optimizer.py` | `p·V(risk) − λc·cost − λl·latency + (1−p)·catch·rescue`, hard caps, what-if replanning |
| Reliability | `justenough/reliability/fusion.py` | signals → logistic fusion → isotonic; ECE, Brier, reliability curves |
| Controller | `justenough/controller/` | LTT gate, diagnoser, MarginalCompute repair selection, replan log |
| Learning | `justenough/learning/` | 8 × 6 Thompson bandit, Page-Hinkley drift, rolling calibrator, shadow audits |
| Runtime | `justenough/executor/` | async DAG runner, budget governor, circuit breakers, fault injection, self-healing |
| Gateway | `justenough/gateway/app.py` | `/v1/chat/completions` (gate-before-token SSE), models, feedback, traces, replay, events, status, metrics |
| Mission Control | `frontend/` | Command Center, Benchmark Arena, Self-Optimization & Ops |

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
Full list with licences: [`docs/disclosure.md`](docs/disclosure.md).

### Cost accounting

The real bill is $0. Costs are metered from actual token counts at each model's **published
paid rate** (dated and sourced in [`configs/pricing.yaml`](configs/pricing.yaml)); Gemma has no
paid tier on the Gemini API, so it is priced at the OpenRouter market rate for the same open
weights. Local models carry a disclosed shadow price per wall-clock second, reported separately.

### Latency accounting

Benchmark latency is the replayed critical path of each plan's DAG, using each model call's
service time (the successful HTTP attempt). Time spent queued behind free-tier rate-limit
pacing or retrying 503 "high demand" responses is excluded; on a paid tier it would not exist.
Gemma's latency includes its hidden thinking tokens.

## Benchmark

1,000 items in eight slices, split by a fixed seed into train 400 / cal 300 / test 300
(`data/splits/MANIFEST.json` records hashes and the leak check).

| Slice | Items | Source | Grader |
|---|---:|---|---|
| trivial | 120 | project-authored trivia | alias |
| tool_math | 120 | arithmetic, GST, unit and date questions, references computed in code | numeric / exact |
| multistep_math | 130 | GSM8K | numeric |
| knowledge_mcq | 150 | MMLU | mcq |
| grounded_qa | 180 | project knowledge bases + SQuAD v2 (including unanswerable) | alias / squad_f1 / unanswerable |
| high_risk | 130 | KB policy questions, finance calculations, MedMCQA | alias / numeric / mcq |
| vision | 60 | synthetic invoices | numeric / exact |
| mock_db | 110 | lookups over the mock database | exact / numeric |

* **Graders are deterministic** (`bench/graders.py`); no LLM judges any headline number.
* **Oracle labels** (`data/oracle/`): every feasible template on every train and cal item with
  failover and healing off, so each label reflects that template alone. Unlabelled runs (a
  spent quota, a deadline) are kept as explicit rows and excluded, never filled in.
* **Test split** is used only for baselines, ablations and the final benchmark. Because free-tier
  throughput is limited, the test evaluation uses a fixed-seed **stratified subset of 150 items**
  (`JE_TEST_SUBSET=150`; every slice keeps its share).

## Limitations

* Free-tier endpoints are slow and often busy (Gemma answered 503 on most bursts); live
  latency in the dashboard can be far above the service-time figures reported here.
* The gate's guarantee holds under exchangeability between calibration and live traffic; with
  141–282 calibration items, alphas below 0.08 cannot be certified and are reported as such.
* The oracle covers nine templates; T0, T2h, T6 and T11 are planned through proxies.
* The test evaluation is a 150-item stratified subset of the 300-item test split.
* Equivalent costs depend on the paid rates recorded in `configs/pricing.yaml`.

## Repository layout

```
configs/            runtime config, model roles, Inference Policy presets, pricing, measured priors
justenough/         core, providers, nodes, planner, estimator, reliability, controller, learning,
                    executor, gateway, engine
bench/              dataset builder, graders, harness, oracle, baselines, training, replay, drift, benchmark
data/               benchmark splits, knowledge bases (one poisoned document), oracle tables
artifacts/          trained estimator, reliability model and certified gates
runs/               reports behind every number in this README
frontend/           Mission Control (Vite + React + React Flow + Recharts)
docs/               disclosure, demo script, Q&A bank
```

## License

MIT
