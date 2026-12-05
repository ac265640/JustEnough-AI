"""Adaptive Inference Optimizer: candidates, constraints, cascade utility, what-if."""

from __future__ import annotations

from justenough.core.policy import InferencePolicy
from justenough.core.types import NeedVector, NodeSpec, PrivacyLevel, Request, RiskClass
from justenough.estimator.model import Estimate
from justenough.estimator.privacy import PrivacyFinding
from justenough.planner.compiler import Compiler
from justenough.planner.optimizer import Optimizer, candidate_routes, predicted_p

CLOUD = {"llm_M", "llm_L", "sc_M", "vlm", "verifier"}
PRIORS = {  # name: (p50 ms, p95 ms, cost)
    "cache": (0, 0, 0), "calc": (0, 0, 0), "datetime_units": (0, 0, 0), "mock_db": (0, 0, 0), "rag_hybrid": (3, 3, 0),
    "vlm": (1200, 4000, 1e-4), "verifier": (4000, 8000, 0), "claim_check": (120, 120, 0), "sc_M": (2400, 6000, 1e-4),
    "llm_S": (150, 180, 0), "llm_M": (1200, 4700, 1.1e-4), "llm_L": (6000, 16000, 1e-3), "llm_M_local": (230, 232, 0),
}


def compiler() -> Compiler:
    return Compiler({n: NodeSpec(name=n, kind="llm" if n.startswith(("llm", "sc")) else "tool", latency_prior_ms=a,
                                 latency_p95_prior_ms=b, cost_prior_usd=c, local=n not in CLOUD)
                     for n, (a, b, c) in PRIORS.items()})


def est(p: dict[str, float], **need: object) -> Estimate:
    nv = NeedVector(**need)  # type: ignore[arg-type]
    return Estimate(nv, p, PrivacyFinding(PrivacyLevel.PUBLIC))


BAL = InferencePolicy(name="balanced")


def test_easy_question_goes_small() -> None:
    d = Optimizer(compiler()).plan(Request(text="Capital of France?"), est({"T2": 0.95, "T3": 0.97, "T5": 0.97}), BAL, has_kb=False)
    assert d.chosen.template == "T2"
    assert d.ms < 5.0
    assert {c.template for c in d.rejected} >= {"T3", "T7"}


def test_hard_question_escalates_and_cascade_prefers_cheap_first_when_close() -> None:
    o = Optimizer(compiler())
    hard = o.plan(Request(text="q"), est({"T2": 0.1, "T3": 0.8, "T5": 0.85}), BAL, has_kb=False)
    assert hard.chosen.template in {"T3", "T5"}
    tool = o.plan(Request(text="2+2"), est({"T1": 0.97, "T2": 0.6, "T3": 0.9}, tool=0.8, tool_type="calc"), BAL, has_kb=False)
    assert tool.chosen.template == "T1"


def test_hard_caps_reject_with_reasons() -> None:
    cheap = InferencePolicy(name="tight", max_cost_usd=0.0001, max_latency_ms=2000)
    d = Optimizer(compiler()).plan(Request(text="q"), est({"T2": 0.3, "T3": 0.9, "T5": 0.9}), cheap, has_kb=False)
    assert d.chosen.template == "T2"
    reasons = {c.key: c.reason for c in d.candidates}
    assert "cost" in (reasons["T3"] or "") and "cost" in (reasons["T7"] or "")


def test_local_only_privacy_never_picks_cloud() -> None:
    local = InferencePolicy(name="private", privacy=PrivacyLevel.LOCAL_ONLY)
    d = Optimizer(compiler()).plan(Request(text="q"), est({"T2": 0.3, "T3": 0.9}), local, has_kb=False)
    assert d.chosen.plan is not None
    assert all(n.node not in CLOUD for n in d.chosen.plan.nodes.values())


def test_kb_hedge_and_compound_candidates() -> None:
    e = est({"T4": 0.8}, info_dependency=0.8, tool=0.8, tool_type="calc", uncertainty=0.5)
    routes = {t for t, _ in candidate_routes(e, has_kb=True)}
    assert {"T4", "T8", "T2h", "T11", "T1"} <= routes
    assert "T11" not in {t for t, _ in candidate_routes(e, has_kb=False)}


def test_high_risk_adds_verified_route_and_proxies_are_labelled() -> None:
    e = est({"T3": 0.7, "T5": 0.8}, risk=0.9, risk_class=RiskClass.HIGH)
    assert ("T7", ("+verify",)) in candidate_routes(e, has_kb=False)
    p, src = predicted_p(e, "T7", ())
    assert p == 0.8 and src.startswith("proxy")
    assert predicted_p(est({}), "T9", ())[1] == "uninformed prior"


def test_what_if_replans_without_models() -> None:
    o = Optimizer(compiler())
    e = est({"T2": 0.5, "T3": 0.85, "T5": 0.9})
    out = o.what_if(Request(text="q"), e, [BAL, InferencePolicy(name="economy", lambda_cost=5000.0)], has_kb=False)
    assert out["balanced"].chosen.template != "T2"
    assert out["economy"].chosen.template == "T2"
