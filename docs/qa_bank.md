# Q&A bank

Answers to the questions judges are most likely to ask. Every number cited
lives in `runs/` (headline table: `runs/bench/final.md`); this file points to
those files instead of repeating figures that a rerun could change.

## The idea

**1. What is JustEnough AI in one sentence?**
An OpenAI-compatible gateway that, for each request, plans the cheapest
inference graph likely to meet the caller's quality, cost, latency and privacy
policy, checks the answer with a calibrated gate before releasing it, and
repairs it at the margin when the gate says no.

**2. How is that different from a model router?**
A router picks one model. JustEnough plans a graph (tools, retrieval, a model
tier, verifier, claim check), predicts each candidate's chance of success,
and then controls the run: a rejected answer is diagnosed and repaired with
the cheapest fix for that failure (add retrieval, add a tool, escalate one
tier), not blindly re-sent to a bigger model. The ablation "No controller
(pure router)" in `runs/bench/ablations.json` measures the difference.

**3. How is it different from a cascade (small, then big)?**
A cascade always starts small and only escalates. The planner can start
directly at a tool or a grounded route when the estimator says the small
model will fail, which saves the wasted first call. Ablation: "No planner
(pure cascade from small)".

**4. Who would use this?**
Any team calling LLMs through the OpenAI API. Adoption is a `base_url`
change; policies are headers (`X-JE-Policy`, `X-JE-Alpha`, `X-JE-Domain`).

**5. Why "just enough"?**
Most requests do not need the strongest model. Spending exactly enough
compute to meet the caller's target, and proving the target was met, is the
whole product.

## The guarantee

**6. What does alpha mean?**
The caller's tolerated error rate among *accepted* answers. With alpha 0.08
the gate only releases an answer when the calibrated evidence says the
accepted error rate stays at or below 8%.

**7. Is that a real guarantee or a heuristic?**
It is a finite-sample statistical guarantee from Learn-then-Test: the
acceptance threshold is chosen on held-out calibration data with a binomial
test and fixed-sequence testing, so the probability that the true accepted
error exceeds alpha is at most delta. It holds under exchangeability
(future traffic resembles calibration traffic); the drift monitor exists
because that assumption can break.

**8. Where do you show it holds?**
`runs/controller_replay.json` (`validity`): for each target alpha, the
measured error among accepted answers on a held-out half of the calibration
split, plus coverage. The Arena view renders that table.

**9. What happens when the gate cannot certify a threshold?**
It says so. A policy whose alpha cannot be certified with the available data
is reported as "not certified", and the system abstains or escalates rather
than pretending.

**10. What does the gate score?**
A fused reliability score: logistic fusion of signals (verifier verdict,
claim-check entailment, self-consistency agreement, hedging and refusal
patterns, truncation, the estimator's prior), then isotonic calibration.
ECE and Brier are in `runs/reliability_report.json`.

## The estimator and planner

**11. How do you predict whether a route will succeed before running it?**
A need estimator: hand-built features, a MiniLM embedding reduced by PCA, a
kNN memory of past outcomes, and one LightGBM head per template, calibrated
with isotonic regression on out-of-fold predictions.

**12. Where do its training labels come from?**
The oracle table: every feasible template run on every training item, graded
deterministically. Labels from the test split are never used for training,
calibration or thresholds.

**13. How does the planner choose?**
Cascade-aware expected utility: probability of success times the value of a
correct answer at that risk level, minus cost and latency penalties, plus
the expected value of a rescue if the gate catches a failure. Hard caps
(cost, latency, privacy) remove routes before scoring.

**14. Can a user see why a route was chosen?**
Yes. Each response carries the chosen route, the counterfactual routes with
their predicted success, cost and latency, and the top feature contributions
(LightGBM `pred_contrib`). The Command Center has a what-if slider that
replans under a different policy.

**15. What are the templates?**
T0 cache, T1 calculator, T1d date/units, T1db typed database call, T2 small
local model, T2h hedged small, T3 medium, T4 retrieval + medium, T5 medium
with thinking budget, T6 self-consistency, T7 strong, T8 retrieval + strong
+ verifier + claim check, T11 compound tool + retrieval + strong.

## Cost and models

**16. Which models do you use?**
Local (Ollama): qwen3 1.7B, qwen3 4B, llama3.2 3B. Cloud, all on free
tiers: Gemma 4 26B MoE (M) and Gemma 4 31B (L) on the Gemini API, Cohere
Command A as verifier, Gemini 3.5 Flash-Lite for images. Full list in
`docs/disclosure.md`.

**17. Your bill is $0. How can you claim cost savings?**
We report *equivalent cost*: tokens actually used, priced at each model's
published paid rate (dated and sourced in `configs/pricing.yaml`). Gemma has
no paid tier on the Gemini API, so it is priced at the OpenRouter market
rate for the same weights. This is stated everywhere a cost appears.

**18. Is local compute free in your numbers?**
No. Local calls carry a disclosed shadow cost per wall-clock second, so the
planner never treats the laptop as free. It is reported separately.

**19. Why a verifier from a different family?**
Errors of models from one family are correlated. A Cohere verifier checking
Gemma answers catches failures a Gemma verifier would share.

**20. What happens when a free tier runs out mid-demo?**
Each role is a failover chain across providers that ends on a local model.
A spent daily quota (429) moves to the next link immediately; the provider
circuit breaker opens on real outages. The outage drill
(`--fault gemini:fail`) shows it live.

## Learning

**21. What does "self-optimizing" mean concretely?**
Four loops: a Thompson-sampling bandit over 8 request clusters × 6
macro-arms adjusts route preferences from outcomes; the kNN memory adds
each new outcome; a rolling isotonic calibrator tracks score drift; shadow
audits re-run a sample of cheap answers on a stronger route to produce
labels without a human.

**22. How do you show learning helps?**
The drift experiment (`runs/drift_*.json`, Ops view): traffic switches to a
new domain mid-stream; the run with learning recovers cost and success
faster than the frozen one.

**23. Why only 48 bandit cells?**
512 cells would never converge on a few hundred demo requests; 48 do.

**24. How do you detect drift?**
Page-Hinkley tests on the novelty of incoming embeddings (input drift) and
on calibration error (score drift). Either raises an alarm in the Ops view.

**25. Could the bandit learn something unsafe?**
It only re-weights among routes that already pass the hard caps and the
privacy policy, and every answer still passes the gate.

## Privacy and safety

**26. How do you handle personal data?**
A regex classifier with checksum validation (Luhn for cards, Verhoeff for
Aadhaar) can only tighten the policy: a request with PII is forced to
local-only models, or redacted under the PII_REDACT policy. It never loosens
a caller's setting.

**27. What is the poisoned document demo?**
The support knowledge base contains a forum post with a prompt-injection
attempt. Retrieved text is trust-tagged, and the claim check and verifier
flag answers that follow the injected instruction.

**28. Can a caller force cloud models off?**
Yes: the `private` preset (or privacy `local_only`) restricts every role to
local models, including the verifier.

## Evaluation

**29. How big is the benchmark?**
1,000 items, split 400 / 300 / 300 (train / cal / test), across eight slices:
trivia, tool math, GSM8K, MMLU, grounded QA, high-risk, vision invoices and
mock-database questions. Manifest with hashes in `data/splits/MANIFEST.json`.

**30. Is any of it LLM-judged?**
No. Grading is deterministic: exact match with number aliases, SQuAD F1
with a recall rule, MCQ letter match, and decline detection for
unanswerable questions (`bench/graders.py`).

**31. What are the baselines?**
Fixed small, fixed medium, fixed large, max (strongest cloud route), max
local, and a hand-written heuristic router, all served through the same
runtime on the test split.

**32. How do you make sure the comparison is fair?**
Same items, same graders, same runtime and response cache; 95% confidence
intervals by bootstrap over items.

**33. Are any numbers simulated?**
The headline table is a live run through the gateway. The optimizer
simulation and the controller replay are labelled as offline replays of
stored outcomes and are never mixed into the headline.

**34. Can I reproduce it?**
`make data oracle train bench` from a clean clone with the free keys in
`.env`. The response cache makes reruns exact and free.

## Engineering

**35. What does the stack look like?**
Python 3.11, FastAPI gateway, async runtime with a DAG executor, SQLite
ledger, LightGBM and scikit-learn, sentence-transformers, React + React Flow
+ Recharts frontend.

**36. How does streaming work if the gate runs after generation?**
Gate before token. With `stream: true` the gateway runs the whole request
(plan, run, gate, any repair) first; while it works the SSE stream carries
only comment lines (`: je.node …` progress events and keep-alives), which
OpenAI clients ignore. Once the gate has decided, the answer is sent as
ordinary `chat.completion.chunk` deltas, then a final chunk with the
`x_justenough` trace. So no ungated token ever reaches the client; the cost
is that time to first token equals the full latency. Streaming cheap routes
directly (the `allow_direct_stream` flag in the policy presets) is not
implemented yet: the flag is read by nothing.

**37. What is the latency overhead of the planner?**
Estimation and planning are local (embedding + LightGBM) and are recorded
per request in the trace; see `runs/bench/final.json`.

**38. How does it fail safely?**
Typed provider errors, circuit breakers, per-role timeouts, failover chains,
node-level repair that keeps the successful parts of a graph, and abstention
when nothing reaches the target.

**39. Is it production-ready?**
It is a working prototype with tests (unit and gateway), CI, Dockerfiles,
API keys and rate limiting. It has not run real customer traffic.

## Limitations

**40. What are the biggest limitations?**
Free-tier endpoints are slow and often busy, which inflates cloud latency;
the guarantee assumes calibration traffic resembles live traffic; the
oracle covers the labelled templates only, and unlabelled templates use
proxies; the benchmark is 1,000 items.

**41. What would you do with more time?**
Label the remaining templates, run the drift experiment on real traffic,
add per-tenant calibration, and price local compute from measured energy.

**42. Why should we believe your numbers?**
Every number comes from a stored run, every model and API is disclosed, and
the test split is touched only by the baselines and the final benchmark.
