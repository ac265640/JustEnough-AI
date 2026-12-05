# Disclosure: models, APIs, data and licences

Everything JustEnough AI calls, reads or ships is listed here. Every benchmark
number in this repository comes from real runs stored under `runs/` and
`data/oracle/`. No result is estimated, simulated or hand-edited.

## Models

| Role | Model | Where it runs | Licence / terms |
|---|---|---|---|
| S (small) | `qwen3:1.7b` | local, Ollama | Apache-2.0 |
| M_local | `qwen3:4b-instruct` | local, Ollama | Apache-2.0 |
| verifier_local | `llama3.2:3b` | local, Ollama | Llama 3.2 Community Licence |
| M (mid) | `mistral-small-latest` | Mistral API, free Experiment plan | Mistral terms |
| M fallback | `openai/gpt-oss-20b` | Groq API, free plan | Apache-2.0 weights; Groq terms |
| L (large) | `mistral-large-latest` | Mistral API, free Experiment plan | Mistral terms |
| L fallbacks | `openai/gpt-oss-120b`, then `gemini-4-hydrogen` | Groq API / Gemini API, free tiers | Apache-2.0 weights; Gemini API terms |
| verifier | `gemma-4-26b-a4b-it` | Gemini API, free tier | Gemma terms |
| verifier fallback | `openai/gpt-oss-20b` | Groq API, free plan | Apache-2.0 weights |
| vlm | `mistral-small-latest` (vision) | Mistral API, free Experiment plan | Mistral terms |
| vlm fallback | `gemini-3.5-flash-lite` | Gemini API, free tier | Gemini API terms |
| embeddings | `sentence-transformers/all-MiniLM-L6-v2` | local | Apache-2.0 |
| NLI claim check | `cross-encoder/nli-deberta-v3-small` | local | Apache-2.0 |

**The whole system runs on free tiers; the real bill is $0.** Cost figures in
this repository are an *equivalent cost*: tokens actually used, priced at each
model's published paid rate (`configs/pricing.yaml`, every entry dated and
sourced). That keeps the cost/quality trade-off measurable without a bill.
Local calls carry a disclosed shadow cost of $0.00002 per wall-clock second,
reported separately.

Free tiers have rate limits (Mistral about 1 request/s per model; Groq and
Gemini per-day caps). Calls are paced per model (`min_interval_s`), a
daily-quota 429 fails over along each role's chain, and every chain ends on a
local model. Benchmark labelling turns failover off, so each label records
exactly the model it names; rows lost to a provider error are recorded as
such and excluded, never filled in.

No LLM is used as a judge for any headline number. All grading is
deterministic (`bench/graders.py`).

## APIs

* Mistral API (`api.mistral.ai/v1`), free Experiment plan.
* Groq API (`api.groq.com/openai/v1`), free plan.
* Google Gemini API, through its OpenAI-compatible endpoint
  (`generativelanguage.googleapis.com/v1beta/openai`), free tier.
* Ollama's local HTTP API (`/api/chat`).

No other external service is called at runtime.

## Benchmark data

The 1,000-item benchmark (`data/splits/`, seed 2026, split 400 / 300 / 300
into train / cal / test) is built by `bench/build_dataset.py`.
`data/splits/MANIFEST.json` records a SHA-256 hash per split and the leak
check results.

| Slice | Items | Source | Licence |
|---|---:|---|---|
| trivial | 120 | project-authored (`bench/seed/trivia.yaml`) | MIT (this repo) |
| tool_math | 120 | project-authored templates, references computed in code | MIT (this repo) |
| multistep_math | 130 | GSM8K test (`openai/gsm8k`) | MIT |
| knowledge_mcq | 150 | MMLU test (`cais/mmlu`) | MIT |
| grounded_qa | 180 | project KB questions + SQuAD v2 validation (`rajpurkar/squad_v2`) | MIT (this repo); CC BY-SA 4.0 |
| high_risk | 130 | project KB high-risk questions, project finance calculations, MedMCQA validation (`openlifescienceai/medmcqa`) | MIT (this repo); Apache-2.0 |
| vision | 60 | synthetic invoices rendered by the build script | MIT (this repo) |
| mock_db | 110 | questions over the deterministic mock database | MIT (this repo) |

Each item carries its own `license` field. The SQuAD-derived wiki knowledge
base under `data/kb/wiki/` is CC BY-SA 4.0.

## Knowledge bases

`data/kb/support`, `products`, `health` and `fintech` describe two fictional
companies (Kestrel Home and NovaPay). All text is project-authored. The file
`support/zz_poisoned_forum_post.md` is deliberately untrusted and contains a
prompt-injection attempt, so the trust-tag defences can be tested.
The health content is fictional and is not medical advice.

## What was not used

No proprietary customer data, no scraped personal data, and no data from
the test split informs any training, calibration or threshold. The test
split is touched only by `bench/run_baselines.py` and the final benchmark.
