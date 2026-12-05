# JustEnough AI gateway on a Hugging Face Space (Docker SDK, free "CPU basic": 2 vCPU, 16 GB RAM).
# The Space holds only this file and README.md; the code is cloned from the public GitHub repo at
# build time, so GitHub stays the single source of truth. Ollama runs inside the container, so the
# local tiers (S, M_local, verifier_local) are the same models as on the laptop, on the Space's CPU.
# API keys come from the Space's secrets as environment variables; nothing secret is in the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf OLLAMA_MODELS=/opt/ollama OLLAMA_HOST=127.0.0.1:11434 OLLAMA_KEEP_ALIVE=2h \
    JE_HOST=0.0.0.0 JE_PORT=7860 JE_RESPONSE_CACHE=runs/demo_cache.db JE_RATE_PER_MIN=30 HOME=/home/user

RUN apt-get update && apt-get install -y --no-install-recommends curl git libgomp1 zstd ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://ollama.com/install.sh | sh

# The local models, pulled once into the image (about 6 GB).
RUN ollama serve > /tmp/ollama.log 2>&1 & \
    for i in $(seq 1 30); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 1; done; \
    ollama pull qwen3:1.7b && ollama pull qwen3:4b-instruct && ollama pull llama3.2:3b

# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build.
RUN pip install --upgrade pip && pip install torch --index-url https://download.pytorch.org/whl/cpu

# Re-clone whenever main moves (the ref file changes, so Docker's cache is invalidated here).
ARG REPO=https://github.com/ac265640/JustEnough-AI.git
ADD https://api.github.com/repos/ac265640/JustEnough-AI/git/refs/heads/main /tmp/main.json
RUN git clone --depth 1 "$REPO" /app
WORKDIR /app
RUN pip install . && python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/nli-deberta-v3-small')" \
    && python -c "from justenough.nodes.mock_db import build_mock_db; build_mock_db()"

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user || true; mkdir -p runs && chown -R 1000 /app /opt/hf /opt/ollama /home/user
USER 1000
EXPOSE 7860
CMD ["sh", "deploy/hf-space/start.sh"]
