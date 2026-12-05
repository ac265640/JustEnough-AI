"""Shared local MiniLM embedder.

One instance serves the cache, the kNN outcome memory and dense retrieval, so
a request is embedded once. Vectors are L2-normalised, so cosine similarity
is a dot product. Loaded lazily on first use and kept on CPU: at batch size 1
MiniLM runs in a few ms, and keeping it off the GPU avoids contending with
Ollama for unified memory.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384


# All local neural inference (MiniLM embedder, DeBERTa NLI) is serialised
# through one lock and one worker thread. Concurrent forward passes of two
# PyTorch models from different threads intermittently deadlock on macOS;
# the models are small, so serialising costs a few milliseconds at most.
TORCH_LOCK = threading.RLock()
_LOCAL_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-infer")


async def run_local(fn: Callable[..., T], *args: Any) -> T:
    """Run CPU-bound local-model work on the dedicated inference thread."""
    return await asyncio.get_running_loop().run_in_executor(_LOCAL_POOL, lambda: fn(*args))


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model: Any = SentenceTransformer(model_name, device=device)
        self._lock = TORCH_LOCK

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
    from justenough.nodes.onnx_models import OnnxEmbedder, use_onnx

    return OnnxEmbedder() if use_onnx() else Embedder()  # type: ignore[return-value]
