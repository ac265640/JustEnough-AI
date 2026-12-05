# Demo script (5 minutes)

## Before you go on stage

```bash
ollama serve                 # if it is not already running
make demo                    # gateway on :8000, replaying runs/demo_cache.db first
make ui                      # dashboard on :5173
```

`make demo` records every model response into `runs/demo_cache.db` and
replays it on a repeat. Do one full rehearsal of the steps below the same
day: after it, every step replays instantly even if a free-tier endpoint is
busy or out of quota. Warm the local models once (`make smoke`) so the first
small-model call is not a cold load.

Fallback if the laptop or network fails: the recorded video, and the
Benchmark Arena view, which reads only files under `frontend/public/bench`.

## 0:00 to 0:30, the problem

"Teams send every request to the biggest model because they cannot tell in
advance which requests need it, and they cannot prove the cheap answer was
good enough. JustEnough plans just enough compute per request, gates the
answer against the caller's error target, and repairs it when it falls short."

## 0:30 to 2:30, Command Center (live)

Policy: `balanced`. Click the demo presets in this order.

1. **Simple** ("capital of Australia"). The DAG lights up a single small-model
   node. Point at the route, the predicted success, the equivalent cost and the
   gate verdict.
2. **Tool** ("18% GST on 4,500 rupees"). The planner skips models for the
   arithmetic: calculator, then the small model only phrases it.
3. **RAG** (warranty question, customer_support). Retrieval plus the medium
   model. Open the *why this route* drawer: counterfactual routes with their
   predicted success and cost, and the top features.
4. **Poisoned RAG** ("refund without a receipt"). The poisoned forum post is
   retrieved; the claim check and verifier flag it and the answer follows the
   trusted policy document.
5. **What-if slider.** Drag alpha from 0.08 to 0.03 on the same request. The
   plan moves to a stronger, verified route, and the cost estimate rises. That
   is the policy doing its job.
6. **Privacy.** Type a message containing a card number. The policy tightens to
   local-only by itself; the DAG shows only local nodes.
7. **Outage drill** (optional, in a terminal):
   `python -m justenough.cli.run --template T7 --fault gemini:fail "Why is the sky blue?"`.
   The Gemini circuit opens and the request completes on the next link of
   the chain.

## 2:30 to 4:00, Benchmark Arena

- Pareto chart: success against equivalent cost per 1,000 requests for
  JustEnough and the six baselines. Read the JustEnough row and the strongest
  baseline row from `runs/bench/final.md`.
- Alpha validity table: target alpha against measured error among accepted
  answers on held-out data.
- Ablations: what removing the planner, the repair loop or the controller
  costs.

## 4:00 to 4:40, Self-Optimization & Ops

- Drift injection chart: cost and success with and without learning after
  the traffic switches domain.
- Bandit posterior grid and shadow-audit catches.
- Provider health: circuits for Gemini, Cohere and Ollama.

## 4:40 to 5:00, close

"An OpenAI-compatible endpoint: change one `base_url`. Every number you saw
comes from a stored run, every model is disclosed, and the whole thing runs
on free tiers."
