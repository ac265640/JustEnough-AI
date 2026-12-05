# Deployment

| Piece | Where | Files |
|---|---|---|
| Website and console | Vercel, project `justenough-ai` | [`frontend/vercel.json`](../frontend/vercel.json), [`frontend/.vercelignore`](../frontend/.vercelignore) |
| Gateway (FastAPI) | Render free plan, Singapore | [`render.yaml`](../render.yaml), [`configs/render.yaml`](../configs/render.yaml), [`deploy/render/`](../deploy/render) |
| NLI claim checker | Vercel Python function, project `justenough-nli` | [`deploy/vercel-nli/`](../deploy/vercel-nli) |
| Keep-warm ping | GitHub Actions, every 10 minutes | [`.github/workflows/keep-warm.yml`](../.github/workflows/keep-warm.yml) |
| Local stack | Docker Compose, Ollama on the host | [`deploy/docker/`](../deploy/docker) |

Model API keys live only in each host's secret settings and in a local, git-ignored `.env`
(template: [`.env.example`](../.env.example)). None is in the repository or its history.

## The hosted demo, and how it differs from the benchmarked build

The benchmark ran the laptop build (`configs/default.yaml`: Ollama models on an M-series Mac,
PyTorch for MiniLM and the NLI checker). No free host without a card has room for that, so the
public demo runs a variant on Render's free plan (512 MB, no GPU) and Vercel:

| Part | Laptop build (benchmarked) | Hosted demo |
|---|---|---|
| S, M_local, verifier_local | `qwen3:1.7b`, `qwen3:4b-instruct`, `llama3.2:3b` on Ollama | `qwen/qwen3.8-27b` on Groq (same family as Qwen3, larger); no logprobs, so those reliability signals are missing |
| Privacy mode (`local_only`) | served on the laptop | refused with HTTP 422: there is no on-device model |
| MiniLM embeddings | PyTorch | ONNX Runtime, the model's own ONNX export: vectors match to 2e-7 |
| DeBERTa-v3 NLI claim check | PyTorch, in process | its int8 ONNX export in a Vercel function ([`deploy/vercel-nli`](../deploy/vercel-nli)): probabilities within 0.03 of PyTorch, same labels on our check pairs |
| Everything else | | identical: planner, estimator, gate, repair, learner, cache, cloud roles, prices |

The planner keeps the priors measured on the laptop, so it routes as the benchmarked system does;
the hosted S tier is metered at Groq's published rate ($0.80 / $4.00 per million tokens), not as
free local compute. The free server sleeps after 15 idle minutes (a scheduled ping keeps it awake;
the first request after a sleep takes about a minute). No number in the README or in [results.md](results.md) comes from the hosted demo.


## Run the gateway in Docker

The image holds the gateway, the knowledge bases and the trained artifacts; Ollama stays on the host
so it can use the GPU.

```bash
cp .env.example .env    # add the free API keys
docker compose -f deploy/docker/docker-compose.yml up --build
# gateway on http://localhost:8000/v1, console on http://localhost:3000
```

## Deploy your own copy

1. **Gateway on Render.** New Blueprint from this repository ([`render.yaml`](../render.yaml)), then set the
   model keys it lists as secrets. The build installs [`deploy/render/requirements.txt`](../deploy/render/requirements.txt)
   and runs [`deploy/render/build.py`](../deploy/render/build.py), which fetches the ONNX models and pre-computes the
   knowledge-base vectors so the 512 MB instance starts without the embedding peak.
2. **NLI function on Vercel.** `cd deploy/vercel-nli && vercel deploy --prod`, set `JE_NLI_TOKEN`, then give the
   gateway the same token and the function's URL as `JE_NLI_URL`.
3. **Website on Vercel.** `cd frontend && vercel deploy --prod` with `VITE_API_BASE` set to the gateway's URL.
