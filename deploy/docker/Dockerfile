# JustEnough AI gateway. Ollama runs on the host (Apple Silicon GPU); the
# container reaches it through JE_OLLAMA_URL.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf JE_HOST=0.0.0.0 JE_PORT=8000 JE_OLLAMA_URL=http://host.docker.internal:11434
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY justenough ./justenough
RUN pip install --upgrade pip && pip install . && \
    python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/nli-deberta-v3-small')"

COPY configs ./configs
COPY data/kb ./data/kb
COPY artifacts ./artifacts
RUN python -c "from justenough.nodes.mock_db import build_mock_db; build_mock_db()"

RUN useradd --create-home app && mkdir -p runs && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8000/healthz || exit 1
CMD ["justenough-gateway"]
