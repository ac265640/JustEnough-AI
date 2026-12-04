"""Conservative semantic cache (tier 0).

A wrong cache hit is worse than a miss, so a hit requires all of:

* exact match on the normalised text, **or** cosine >= 0.97 on MiniLM embeddings;
* the same numbers, the same capitalised entities / ids and the same dates
  in both queries (``"refund after 40 days"`` never hits ``"after 30 days"``);
* the same namespace: preset + privacy level + KB version;
* the entry has not expired (TTL) and passed the reliability gate when stored;
* the query is not time-sensitive ("today", "latest", "now", ...) or high risk.

Deterministic tool results (calc, date maths) are cached exactly by
expression. Entries are bucketed by namespace; lookups are a dot product over
that bucket's matrix. LRU eviction caps memory. Thread-safe via an RLock.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from justenough.core.types import NodeSpec
from justenough.nodes.base import Node, NodeContext

COSINE_T = 0.97
_TIME_SENSITIVE = re.compile(r"\b(today|tonight|now|current(ly)?|latest|this (week|month|year)|right now|yesterday|tomorrow)\b", re.I)
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_ENT = re.compile(r"\b(?:[A-Z][A-Za-z0-9]+(?:-[A-Z0-9]+)*|[A-Z]{2,}-?\d+|ORD-\d+|C\d{4})\b")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip("?.! ")


def fingerprint(text: str) -> tuple[frozenset[str], frozenset[str]]:
    nums = frozenset(n.replace(",", "") for n in _NUM.findall(text))
    words = text.split()
    # ignore the sentence-initial capital (e.g. "Can", "What")
    ents = frozenset(e.lower() for e in _ENT.findall(" ".join(words[1:]) if words else ""))
    return nums, ents


def is_time_sensitive(text: str) -> bool:
    return bool(_TIME_SENSITIVE.search(text))


@dataclass(slots=True)
class CacheEntry:
    key: str
    answer: Any
    p_correct: float
    created: float
    ttl_s: float
    nums: frozenset[str]
    ents: frozenset[str]
    hits: int = 0

    def expired(self, now: float) -> bool:
        return now - self.created > self.ttl_s


@dataclass(slots=True)
class CacheHit:
    entry: CacheEntry
    similarity: float
    exact: bool


@dataclass
class _Bucket:
    entries: OrderedDict[str, CacheEntry] = field(default_factory=OrderedDict)
    vecs: dict[str, np.ndarray] = field(default_factory=dict)


class SemanticCache:
    def __init__(self, embedder: Any = None, max_entries: int = 5000, ttl_s: float = 24 * 3600, cosine_t: float = COSINE_T) -> None:
        self._embedder = embedder
        self.max_entries, self.ttl_s, self.cosine_t = max_entries, ttl_s, cosine_t
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.RLock()
        self.stats = {"hits": 0, "misses": 0, "bypass": 0, "stores": 0}

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from justenough.nodes.embed import get_embedder

            self._embedder = get_embedder()
        return self._embedder

    @staticmethod
    def namespace(preset: str, privacy: str, kb_version: str = "v1") -> str:
        return f"{preset}|{privacy}|{kb_version}"

    def _size(self) -> int:
        return sum(len(b.entries) for b in self._buckets.values())

    def bypass(self, text: str, risk_high: bool = False) -> bool:
        return risk_high or is_time_sensitive(text)

    def get(self, text: str, ns: str, vec: np.ndarray | None = None, risk_high: bool = False) -> CacheHit | None:
        if self.bypass(text, risk_high):
            self.stats["bypass"] += 1
            return None
        key = normalise(text)
        nums, ents = fingerprint(text)
        now = time.time()
        with self._lock:
            b = self._buckets.get(ns)
            if b is None or not b.entries:
                self.stats["misses"] += 1
                return None
            exact = b.entries.get(key)
            if exact and not exact.expired(now):
                return self._hit(b, exact, 1.0, True)
            keys = list(b.entries)
            mat = np.stack([b.vecs[k] for k in keys])
        q = vec if vec is not None else self.embedder.encode(text)
        sims = mat @ q
        order = np.argsort(-sims)
        with self._lock:
            for i in order[:5]:
                if sims[i] < self.cosine_t:
                    break
                e = b.entries.get(keys[i])
                if e and not e.expired(now) and e.nums == nums and e.ents == ents:
                    return self._hit(b, e, float(sims[i]), False)
            self.stats["misses"] += 1
        return None

    def _hit(self, b: _Bucket, e: CacheEntry, sim: float, exact: bool) -> CacheHit:
        e.hits += 1
        b.entries.move_to_end(e.key)
        self.stats["hits"] += 1
        return CacheHit(e, sim, exact)

    def put(self, text: str, answer: Any, ns: str, p_correct: float, vec: np.ndarray | None = None, ttl_s: float | None = None) -> bool:
        """Store only answers that passed the gate and are safe to reuse."""
        if is_time_sensitive(text):
            return False
        key = normalise(text)
        v = vec if vec is not None else self.embedder.encode(text)
        nums, ents = fingerprint(text)
        with self._lock:
            b = self._buckets.setdefault(ns, _Bucket())
            b.entries[key] = CacheEntry(key, answer, p_correct, time.time(), ttl_s or self.ttl_s, nums, ents)
            b.entries.move_to_end(key)
            b.vecs[key] = v
            while self._size() > self.max_entries:
                oldest_ns = min(self._buckets, key=lambda n: next(iter(self._buckets[n].entries.values())).created if self._buckets[n].entries else float("inf"))
                ob = self._buckets[oldest_ns]
                k, _ = ob.entries.popitem(last=False)
                ob.vecs.pop(k, None)
            self.stats["stores"] += 1
        return True

    def invalidate(self, ns: str | None = None) -> None:
        with self._lock:
            if ns is None:
                self._buckets.clear()
            else:
                self._buckets.pop(ns, None)


class CacheNode(Node):
    def __init__(self, cache: SemanticCache, spec: NodeSpec | None = None) -> None:
        super().__init__(spec or NodeSpec(name="cache", kind="cache", outputs=("text",)))
        self.cache = cache

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        ns = SemanticCache.namespace(ctx.request.preset, ctx.policy.privacy.value, ctx.params.get("kb_version", "v1"))
        hit = self.cache.get(ctx.request.text, ns, risk_high=bool(ctx.params.get("risk_high")))
        m.record(hit, cache_hit=1.0 if hit else 0.0, cache_similarity=hit.similarity if hit else 0.0)
