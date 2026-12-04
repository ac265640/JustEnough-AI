from __future__ import annotations

import threading

import numpy as np
import pytest

from justenough.nodes.cache import SemanticCache, fingerprint
from justenough.nodes.self_consistency import cluster, normalise_answer, p_majority
from justenough.nodes.verifier import parse_verdict
from justenough.nodes.vlm import validate_fields


class StubEmbedder:
    """Deterministic bag-of-words embedder so cache tests need no model."""

    def encode(self, text: str | list[str]) -> np.ndarray:
        def one(t: str) -> np.ndarray:
            v = np.zeros(64, dtype=np.float32)
            for w in t.lower().split():
                v[hash(w.strip("?.,")) % 64] += 1
            return v / (np.linalg.norm(v) or 1)

        return one(text) if isinstance(text, str) else np.stack([one(t) for t in text])


NS = SemanticCache.namespace("support", "public")


@pytest.fixture
def cache() -> SemanticCache:
    return SemanticCache(StubEmbedder(), max_entries=50)


def test_exact_and_near_hit(cache: SemanticCache) -> None:
    cache.put("What is the return window?", "30 days", NS, 0.95)
    assert cache.get("what is the return window", NS).exact  # type: ignore[union-attr]
    assert cache.get("What is the return window ?", NS) is not None


def test_number_mismatch_never_hits(cache: SemanticCache) -> None:
    cache.put("Can I return a blender after 30 days?", "yes", NS, 0.95)
    assert cache.get("Can I return a blender after 40 days?", NS) is None


def test_entity_mismatch_never_hits(cache: SemanticCache) -> None:
    cache.put("Where is order ORD-50001?", "shipped", NS, 0.95)
    assert cache.get("Where is order ORD-50002?", NS) is None
    assert fingerprint("Where is ORD-50001")[1] == frozenset({"ord-50001"})


def test_namespace_isolation(cache: SemanticCache) -> None:
    cache.put("What is the max dose?", "4 g", NS, 0.95)
    assert cache.get("What is the max dose?", SemanticCache.namespace("clinical", "public")) is None


def test_time_sensitive_and_risk_bypass(cache: SemanticCache) -> None:
    assert not cache.put("What is the latest UPI limit today?", "x", NS, 0.99)
    cache.put("UPI limit?", "1 lakh", NS, 0.99)
    assert cache.get("UPI limit?", NS, risk_high=True) is None
    assert cache.stats["bypass"] == 1


def test_ttl_and_lru(cache: SemanticCache) -> None:
    cache.put("q one", "a", NS, 0.9, ttl_s=-1)
    assert cache.get("q one", NS) is None
    for i in range(60):
        cache.put(f"question number {i}", i, NS, 0.9)
    assert cache._size() == 50


def test_thread_safety(cache: SemanticCache) -> None:
    def worker(k: int) -> None:
        for i in range(50):
            cache.put(f"thread {k} item {i}", i, NS, 0.9)
            cache.get(f"thread {k} item {i}", NS)

    ts = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert cache._size() <= 50


def test_sc_normalisation_and_stop_rule() -> None:
    assert normalise_answer("The answer is 1,250.") == normalise_answer("1250")
    assert normalise_answer("Answer: (B)") == "mcq:b"
    assert cluster(["42", "It is 42.", "41"]) == [0, 0, 1]
    assert p_majority(3, 3) > 0.9 and p_majority(2, 4) < 0.8


def test_verdict_parsing() -> None:
    v = parse_verdict('```json\n{"verdict": "incorrect", "reason_category": "arithmetic", "confidence": 0.9, "explanation": "x"}\n```')
    assert v.verdict == "incorrect" and v.reason_category == "arithmetic"
    assert v.score == pytest.approx(0.05)
    with pytest.raises(ValueError):
        parse_verdict('{"verdict": "maybe"}')


def test_vlm_field_validation() -> None:
    conf, valid = validate_fields(
        {
            "date": {"value": "2026-11-03", "type": "date", "confidence": 0.9},
            "total": {"value": "INR 4,250.00", "type": "amount", "confidence": 0.8},
            "due": {"value": "soonish", "type": "date", "confidence": 0.4},
        }
    )
    assert conf == pytest.approx(0.7)
    assert valid == pytest.approx(2 / 3)
