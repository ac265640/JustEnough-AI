"""Live-path wiring: trusted-only repair, the answer cache (T0) and the learner correction."""

from __future__ import annotations

from types import SimpleNamespace

from justenough.controller.diagnoser import diagnose
from justenough.controller.gate import GateFit
from justenough.core.policy import InferencePolicy
from justenough.core.types import NeedVector, PrivacyLevel, Request
from justenough.engine import Engine
from justenough.estimator.model import Estimate
from justenough.estimator.privacy import PrivacyFinding
from justenough.nodes.cache import SemanticCache
from tests.unit.test_cache_sc_parsers import StubEmbedder
from tests.unit.test_optimizer import compiler


def test_untrusted_evidence_repairs_with_trusted_only_retrieval() -> None:
    d = diagnose("T4", {"retrieve.untrusted_share": 0.4}, NeedVector(), has_kb=True)
    assert d.label == "untrusted_evidence"
    assert d.repairs[0].route == "T4" and d.repairs[0].kind == "requery" and d.repairs[0].modifiers == ("+trusted",)
    assert diagnose("T2", {"untrusted_share": 0.2}, NeedVector(), has_kb=True).repairs[0].route == "T4"
    assert diagnose("T4", {"untrusted_share": 0.0}, NeedVector(), has_kb=True).label != "untrusted_evidence"
    plan = compiler().compile("T4", Request(text="q"), InferencePolicy(name="b"), ("+trusted",))
    assert all(n.params.get("trusted_only") for n in plan.nodes.values() if n.node.startswith("rag_"))


class _Bus:
    def __init__(self) -> None:
        self.events: list[str] = []

    def emit(self, kind: str, *_: object, **__: object) -> None:
        self.events.append(kind)


def _engine(enabled: bool = True) -> SimpleNamespace:
    est = Estimate(NeedVector(), {"T2": 0.8}, PrivacyFinding(PrivacyLevel.PUBLIC))
    rt = SimpleNamespace(cache=SemanticCache(StubEmbedder(), max_entries=10), bus=_Bus())
    e = SimpleNamespace(cache_enabled=enabled, rt=rt, estimator=SimpleNamespace(estimate=lambda *_: est),
                        gates={0.1: GateFit(0.1, 0.1, 0.7, 100, 5, 0.01, True)}, _cache_ns=Engine._cache_ns)
    return e


def test_answer_cache_serves_certified_answers_only() -> None:
    e, pol = _engine(), InferencePolicy(name="balanced", alpha=0.1)
    req = Request(text="What is the capital of Australia?")
    vec = StubEmbedder().encode(req.text)
    assert Engine._cache_lookup(e, req, pol, None, vec) is None  # empty cache
    e.rt.cache.put(req.text, "Canberra", Engine._cache_ns(req, pol, None), 0.9, vec=vec)
    hit = Engine._cache_lookup(e, req, pol, None, vec)
    assert hit is not None and hit.route == "T0" and hit.answer == "Canberra" and hit.accepted
    assert e.rt.bus.events == ["cache_hit"]
    e.rt.cache.put("What is the capital of France?", "Paris", Engine._cache_ns(req, pol, None), 0.5,
                   vec=StubEmbedder().encode("What is the capital of France?"))
    low = Request(text="What is the capital of France?")
    assert Engine._cache_lookup(e, low, pol, None, StubEmbedder().encode(low.text)) is None  # below tau
    assert Engine._cache_lookup(_engine(enabled=False), req, pol, None, vec) is None  # benchmark mode
