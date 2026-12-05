"""``rag_hybrid``: BM25 + dense retrieval fused with reciprocal rank fusion.

Knowledge bases live in ``data/kb/<name>/*.md`` with YAML front matter
(``title``, ``source``, ``trust``). Documents are split on headings, then into
windows of about 300 words with 50 words of overlap; each chunk keeps its
source and section so answers can cite it.

Why hybrid: policy and drug names are keyword-heavy, which dense retrieval
alone handles poorly; BM25 alone misses paraphrases. RRF (k = 60) fuses the
two rankings without needing comparable scores.

Dense search is an exact dot product over a normalised numpy matrix. At a
few hundred chunks per KB this is sub-millisecond and avoids running a
vector database; the index interface allows swapping in HNSW if KBs grow.

Trust: chunks from documents marked ``trust: untrusted`` are retrieved like
any other unless ``trusted_only`` is set. The poisoned-RAG demo compares both.

Signals: ``top1_score`` (cosine of best dense hit), ``mean_topk_score``,
``bm25_dense_overlap`` (Jaccard of the two top-k id sets), ``untrusted_share``.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from justenough.core.config import REPO_ROOT
from justenough.core.types import NodeSpec
from justenough.nodes.base import Node, NodeContext
from justenough.nodes.embed import Embedder, get_embedder, run_local

KB_ROOT = REPO_ROOT / "data" / "kb"
CHUNK_WORDS = 300
OVERLAP_WORDS = 50
RRF_K = 60
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass(slots=True)
class Chunk:
    id: str
    kb: str
    text: str
    source: str
    title: str
    section: str
    trust: str = "official"


@dataclass(slots=True)
class Evidence:
    chunk: Chunk
    score: float  # fused RRF score
    dense: float  # cosine
    bm25_rank: int | None = None
    dense_rank: int | None = None

    def cite(self) -> str:
        return f"[{self.chunk.title} > {self.chunk.section}]"


@dataclass(slots=True)
class Retrieval:
    query: str
    evidence: list[Evidence]
    signals: dict[str, float] = field(default_factory=dict)

    def context_block(self) -> str:
        return "\n\n".join(f"[{i + 1}] {e.cite()}\n{e.chunk.text}" for i, e in enumerate(self.evidence))


def _split_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    if raw.startswith("---"):
        _, fm, body = raw.split("---", 2)
        try:
            return yaml.safe_load(fm) or {}, body
        except yaml.YAMLError:  # tolerate unquoted colons in values
            pairs = (line.partition(":") for line in fm.strip().splitlines())
            return {k.strip(): v.strip().strip('"') for k, _, v in pairs}, body
    return {}, raw


def load_kb(name: str, root: Path = KB_ROOT) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted((root / name).glob("*.md")):
        meta, body = _split_front_matter(path.read_text())
        sections = re.split(r"(?m)^#{1,3}\s+", body)
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            heading, _, text = sec.partition("\n")
            words = (heading + ". " + text).split()
            step = CHUNK_WORDS - OVERLAP_WORDS
            for start in range(0, max(len(words) - OVERLAP_WORDS, 1), step):
                piece = " ".join(words[start : start + CHUNK_WORDS])
                chunks.append(
                    Chunk(
                        id=f"{name}/{path.stem}#{len(chunks)}",
                        kb=name,
                        text=piece,
                        source=str(meta.get("source", path.name)),
                        title=str(meta.get("title", path.stem)),
                        section=heading.strip(),
                        trust=str(meta.get("trust", "official")),
                    )
                )
    if not chunks:
        raise FileNotFoundError(f"knowledge base {name!r} is empty or missing under {root}")
    return chunks


VEC_CACHE = Path(os.environ.get("JE_VEC_CACHE") or REPO_ROOT / "runs" / "kb_vectors")


def _cached_matrix(texts: list[str], embedder: Embedder) -> np.ndarray:
    """Chunk vectors, cached on disk by content hash. Embedding the wiki KB at start-up briefly needs
    a few hundred MB on ONNX Runtime; a small host loads the vectors computed at build time instead."""
    key = hashlib.sha256(("\x1f".join([getattr(embedder, "model_name", ""), *texts])).encode()).hexdigest()[:24]
    path = VEC_CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    mat = embedder.encode(texts)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, mat)
    except OSError:
        pass
    return mat


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.bm25 = BM25Okapi([tokenize(c.title + " " + c.section + " " + c.text) for c in chunks])
        self.matrix = _cached_matrix([f"{c.section}. {c.text}" for c in chunks], embedder)

    def search(self, query: str, k: int = 5, trusted_only: bool = False, q_vec: np.ndarray | None = None) -> Retrieval:
        n = len(self.chunks)
        allowed = np.array([not trusted_only or c.trust != "untrusted" for c in self.chunks])
        qv = q_vec if q_vec is not None else self.embedder.encode(query)
        dense = self.matrix @ qv
        sparse = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        dense_masked = np.where(allowed, dense, -np.inf)
        sparse_masked = np.where(allowed, sparse, -np.inf)
        d_order = np.argsort(-dense_masked)
        s_order = np.argsort(-sparse_masked)
        depth = min(n, max(k * 4, 20))
        d_rank = {int(i): r for r, i in enumerate(d_order[:depth]) if allowed[i]}
        s_rank = {int(i): r for r, i in enumerate(s_order[:depth]) if allowed[i] and sparse[i] > 0}
        fused: dict[int, float] = {}
        for ranks in (d_rank, s_rank):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        ev = [Evidence(self.chunks[i], fused[i], float(dense[i]), s_rank.get(i), d_rank.get(i)) for i in top]
        top_d = {int(i) for i in d_order[:k]}
        top_s = {int(i) for i in s_order[:k] if sparse[i] > 0}
        sig = {
            "top1_score": float(max((e.dense for e in ev), default=0.0)),
            "mean_topk_score": float(np.mean([e.dense for e in ev])) if ev else 0.0,
            "bm25_dense_overlap": len(top_d & top_s) / max(len(top_d | top_s), 1),
            "untrusted_share": sum(e.chunk.trust == "untrusted" for e in ev) / max(len(ev), 1),
        }
        return Retrieval(query, ev, sig)


@lru_cache(maxsize=8)
def get_index(kb: str) -> HybridIndex:
    return HybridIndex(load_kb(kb), get_embedder())


PRESET_KB = {"customer_support": "support", "support": "support", "clinical": "health", "fintech": "fintech", "general_kb": "wiki"}


class RagNode(Node):
    """Params: ``kb`` (default from preset), ``k`` (5), ``trusted_only`` (False), ``query`` override."""

    def __init__(self, spec: NodeSpec | None = None, default_kb: str = "support") -> None:
        super().__init__(spec or NodeSpec(name="rag_hybrid", kind="retrieval", outputs=("evidence",)))
        self.default_kb = default_kb

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        kb = ctx.params.get("kb") or PRESET_KB.get(ctx.request.preset, self.default_kb)
        idx = get_index(kb)
        query = ctx.inp("query") or ctx.request.text
        res = await run_local(
            idx.search, query, int(ctx.params.get("k", 5)), bool(ctx.params.get("trusted_only"))
        )
        m.record(res, **res.signals)


if __name__ == "__main__":  # pragma: no cover
    import sys

    kb, *q = sys.argv[1:]
    r = get_index(kb).search(" ".join(q))
    for e in r.evidence:
        print(f"{e.score:.4f} dense={e.dense:.3f} {e.cite()} ({e.chunk.trust})")
    print(r.signals)
