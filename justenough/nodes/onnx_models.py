"""The same MiniLM embedder and DeBERTa NLI cross-encoder, on ONNX Runtime instead of PyTorch.

Selected with ``JE_LOCAL_RUNTIME=onnx``. PyTorch alone needs more memory than a 512 MB free
host has; ONNX Runtime runs the models' own published ONNX exports (from their Hugging Face
repositories) in a fraction of that.

* Embedder: ``onnx/model.onnx`` of all-MiniLM-L6-v2 in full precision, with the same mean pooling,
  256-token limit and L2 normalisation as sentence-transformers, so the vectors match the PyTorch
  ones to float precision and the trained estimator, cache and retrieval see the same numbers.
* NLI: the int8-quantised export of nli-deberta-v3-small (the full-precision file is 568 MB).
  ``tests/unit/test_onnx_models.py`` bounds how far its probabilities move from PyTorch's.
"""

from __future__ import annotations

import json
import os
import platform
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

EMBED_REPO = "sentence-transformers/all-MiniLM-L6-v2"
NLI_REPO = "cross-encoder/nli-deberta-v3-small"


def use_onnx() -> bool:
    return os.environ.get("JE_LOCAL_RUNTIME", "").lower() == "onnx"


def _nli_file() -> str:
    if f := os.environ.get("JE_NLI_ONNX_FILE"):
        return f
    return "onnx/model_qint8_arm64.onnx" if platform.machine().lower() in ("arm64", "aarch64") else "onnx/model_quint8_avx2.onnx"


def _session(path: str) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False  # no pooled arena: memory goes back after each call
    opts.intra_op_num_threads = int(os.environ.get("JE_ONNX_THREADS", "1"))
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


def _download(repo: str, *files: str) -> list[str]:
    from huggingface_hub import hf_hub_download

    return [hf_hub_download(repo, f) for f in files]


class OnnxEmbedder:
    model_name = EMBED_REPO

    def __init__(self, max_len: int = 256) -> None:
        from tokenizers import Tokenizer

        model_path, tok_path = _download(EMBED_REPO, "onnx/model.onnx", "tokenizer.json")
        self.tok = Tokenizer.from_file(tok_path)
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.sess = _session(model_path)
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self._lock = threading.Lock()

    def encode(self, texts: list[str] | str, batch_size: int = 32) -> np.ndarray:
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        outs = []
        batch_size = min(batch_size, 4)  # attention activations grow with batch x length^2: keep the peak small
        for i in range(0, len(batch), batch_size):
            enc = self.tok.encode_batch(batch[i:i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            with self._lock:
                hidden = self.sess.run(None, feed)[0]
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            outs.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        out = np.concatenate(outs).astype(np.float32) if outs else np.zeros((0, 384), np.float32)
        return out[0] if single else out


class OnnxCrossEncoder:
    """``predict(pairs)`` returns raw logits, like sentence-transformers' CrossEncoder."""

    def __init__(self, max_len: int = 512) -> None:
        from tokenizers import Tokenizer

        model_path, tok_path, cfg_path = _download(NLI_REPO, _nli_file(), "tokenizer.json", "config.json")
        self.tok = Tokenizer.from_file(tok_path)
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=self.tok.token_to_id("[PAD]") or 0, pad_token="[PAD]")
        self.sess = _session(model_path)
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.id2label = {int(k): v for k, v in json.loads(Path(cfg_path).read_text())["id2label"].items()}
        self._lock = threading.Lock()

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16, **_: Any) -> np.ndarray:
        outs = []
        for i in range(0, len(pairs), batch_size):
            enc = self.tok.encode_batch([tuple(p) for p in pairs[i:i + batch_size]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            with self._lock:
                outs.append(self.sess.run(None, feed)[0])
        return np.concatenate(outs) if outs else np.zeros((0, len(self.id2label)))


@lru_cache(maxsize=1)
def get_onnx_nli() -> tuple[OnnxCrossEncoder, dict[str, int]]:
    m = OnnxCrossEncoder()
    return m, {v.lower(): k for k, v in m.id2label.items()}


class RemoteCrossEncoder:
    """The same NLI model served by the Vercel function ``frontend/api/nli.py`` (``JE_NLI_URL``)."""

    def __init__(self, url: str) -> None:
        import httpx

        self.url = url
        token = os.environ.get("JE_NLI_TOKEN")
        self.client = httpx.Client(timeout=float(os.environ.get("JE_NLI_TIMEOUT_S", "20")),
                                   headers={"Authorization": f"Bearer {token}"} if token else {})
        self.id2label: dict[int, str] = {}

    def predict(self, pairs: list[tuple[str, str]], **_: Any) -> np.ndarray:
        r = self.client.post(self.url, json={"pairs": [list(p) for p in pairs]})
        r.raise_for_status()
        body = r.json()
        self.id2label = {int(k): v for k, v in body["id2label"].items()}
        return np.asarray(body["logits"], dtype=np.float64)


@lru_cache(maxsize=1)
def get_remote_nli(url: str) -> tuple[RemoteCrossEncoder, dict[str, int]]:
    m = RemoteCrossEncoder(url)
    m.predict([("warm-up premise", "warm-up hypothesis")])  # fetches the label map and wakes the function
    return m, {v.lower(): k for k, v in m.id2label.items()}
