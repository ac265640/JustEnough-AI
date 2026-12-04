"""Shared local MiniLM embedder.

One instance serves the cache, the kNN outcome memory and dense retrieval, so
a request is embedded once. Vectors are L2-normalised, so cosine similarity
is a dot product. Loaded lazily on first use and kept on CPU: at batch size 1
MiniLM runs in a few ms, and keeping it off the GPU avoids contending with
Ollama for unified memory.
"""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model: Any = SentenceTransformer(model_name, device=device)
        self._lock = threading.Lock()

    def encode(self, texts: list[str] | str, batch_size: int = 32) -> np.ndarray:
        single = isinstance(texts, str)
        batch = [texts] if single else texts
        with self._lock:
            vecs = self._model.encode(
                batch, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            )
        out = np.asarray(vecs, dtype=np.float32)
        return out[0] if single else out


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
