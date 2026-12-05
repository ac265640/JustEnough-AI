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
| M (mid) | `gemma-4-26b-a4b-it` | Gemini API, free tier (two Google projects, keys rotated) | Gemma terms |
| L (large) | `gemma-4-31b-it` | Gemini API, free tier (keys rotated) | Gemma terms |
| verifier | `command-a-03-2025` (Cohere family, not Gemma) | Cohere API, trial key (1,000 calls/month) | Cohere terms |
| vlm | `gemini-3.5-flash-lite`, then `gemma-4-26b-a4b-it`, then `gemma-4-31b-it` (the final benchmark ran with Gemma 4 26B first) | Gemini API, free tier | Gemini API terms; Gemma terms |
| optional fallbacks | `openai/gpt-oss-20b/120b`, `gemini-4-hydrogen` | Groq free plan, Gemini free tier, used only when their keys are set and have quota | Apache-2.0 weights; Gemini API terms |
| embeddings | `sentence-transformers/all-MiniLM-L6-v2` | local | Apache-2.0 |
| NLI claim check | `cross-encoder/nli-deberta-v3-small` | local | Apache-2.0 |

**The whole system runs on free tiers; the real bill is $0.** Cost figures in
this repository are an *equivalent cost*: tokens actually used, priced at each
model's published paid rate (`configs/pricing.yaml`, every entry dated and
sourced). That keeps the cost/quality trade-off measurable without a bill.
Local calls carry a disclosed shadow cost of $0.00002 per wall-clock second,
reported separately.

Free tiers have rate limits (Gemma about 30 requests/minute and roughly
1,500/day per project, often answering 503 "high demand"; Cohere trial
1,000 calls/month). OpenAI is not used: it has no free tier. Gemma has no
paid tier on the Gemini API, so its equivalent cost is the OpenRouter market
rate for the same open weights. Calls are paced per model (`min_interval_s`), a
daily-quota 429 fails over along each role's chain, and every chain ends on a
local model. Benchmark labelling turns failover off, so each label records
exactly the model it names; rows lost to a provider error are recorded as
such and excluded, never filled in.

No LLM is used as a judge for any headline number. All grading is
deterministic (`bench/graders.py`).

## APIs

* Google Gemini API, through its OpenAI-compatible endpoint
  (`generativelanguage.googleapis.com/v1beta/openai`), free tier.
* Cohere API, OpenAI-compatible endpoint (`api.cohere.ai/compatibility/v1`), trial key.
* Optional, only when a key is configured: Groq API (`api.groq.com/openai/v1`)
  free plan. (Mistral was evaluated and dropped: its API no longer has a free
  plan without pay-as-you-go billing.)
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
