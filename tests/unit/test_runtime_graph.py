"""Graph runtime: compiler, parallelism, budgets, deadlines, circuit breakers, self-healing."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from justenough.core.errors import PolicyViolation, ProviderError, ProviderUnavailable
from justenough.core.policy import InferencePolicy
from justenough.core.pricing import PricingTable
from justenough.core.types import ImagePart, NodeSpec, NodeStatus, PrivacyLevel, Request, Trace
from justenough.executor.budget import BudgetGovernor
from justenough.executor.circuit import CircuitBreaker, CircuitState, Fault, GuardedProvider
from justenough.executor.meter import Meter
from justenough.executor.runner import GraphRunner
from justenough.nodes.base import Node, NodeContext
from justenough.planner import clauses
from justenough.planner.compiler import CompileError, Compiler, topo_layers
from justenough.planner.templates import TEMPLATES, Edge, PlanNode

CLOUD = {"llm_M", "llm_L", "sc_M", "vlm", "verifier"}
NAMES = ["cache", "calc", "datetime_units", "mock_db", "rag_hybrid", "vlm", "verifier", "claim_check",
         "sc_M", "llm_S", "llm_M", "llm_L", "llm_M_local"]


class FakeNode(Node):
    def __init__(self, name: str, delay: float = 0.05, fail: bool = False, cost: float = 0.0, p50: float = 50.0) -> None:
        kind = "llm" if name.startswith(("llm", "sc")) else "tool"
        super().__init__(NodeSpec(name=name, kind=kind, cost_prior_usd=cost, latency_prior_ms=p50,
                                  latency_p95_prior_ms=p50 * 2, local=name not in CLOUD))
        self.delay, self.fail = delay, fail
        self.seen: list[dict[str, Any]] = []

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        self.seen.append(dict(ctx.inputs))
        await asyncio.sleep(self.delay)
        if self.fail:
            raise ProviderUnavailable(self.name, "down")
        m.record(f"{self.name}-out")


def catalogue(**over: FakeNode) -> dict[str, Node]:
    nodes: dict[str, Node] = {n: FakeNode(n) for n in NAMES}
    nodes.update(over)
    return nodes


def setup(cat: dict[str, Node]) -> tuple[Compiler, GraphRunner]:
    meter = Meter(PricingTable({}, 0.0))
    return Compiler({k: v.spec for k, v in cat.items()}), GraphRunner(cat, meter)


def req(text: str = "q", images: bool = False) -> tuple[Request, Trace]:
    r = Request(text=text, images=[ImagePart(b"x")] if images else [])
    return r, Trace(trace_id=r.trace_id, request=r)


POLICY = InferencePolicy(max_latency_ms=10_000, max_cost_usd=1.0)


@pytest.mark.parametrize("tid", sorted(TEMPLATES))
@pytest.mark.parametrize("images", [False, True])
def test_every_template_compiles(tid: str, images: bool) -> None:
    comp, _ = setup(catalogue())
    r, _ = req(images=images)
    plan = comp.compile(tid, r, POLICY)
    assert plan.output in plan.nodes
    if images:
        assert "see" in plan.nodes and plan.layers[0].count("see") == 1


@pytest.mark.parametrize("tid", sorted(TEMPLATES))
def test_local_only_rewrites_cloud_nodes(tid: str) -> None:
    comp, _ = setup(catalogue())
    plan = comp.compile(tid, req()[0], InferencePolicy(privacy=PrivacyLevel.LOCAL_ONLY))
    assert not {n.node for n in plan.nodes.values()} & {"llm_M", "llm_L", "sc_M"}
    with pytest.raises(PolicyViolation):
        comp.compile(tid, req(images=True)[0], InferencePolicy(privacy=PrivacyLevel.LOCAL_ONLY))


def test_modifiers_and_errors() -> None:
    comp, _ = setup(catalogue())
    plan = comp.compile("T3", req()[0], POLICY, ["+claims", "+verify", "+think"])
    assert {"retrieve", "claims", "verify"} <= set(plan.nodes)
    assert plan.nodes["gen"].params["mode"] == "grounded"
    with pytest.raises(CompileError):
        comp.compile("T3", req()[0], POLICY, ["+magic"])
    with pytest.raises(CompileError):
        comp.compile("T99", req()[0], POLICY)


def test_cycle_detected() -> None:
    nodes = {"a": PlanNode("a", "x"), "b": PlanNode("b", "x")}
    with pytest.raises(CompileError):
        topo_layers(nodes, [Edge("a", "b", "p"), Edge("b", "a", "p")])


def test_estimate_uses_critical_path() -> None:
    cat = catalogue(rag_hybrid=FakeNode("rag_hybrid", p50=10), llm_L=FakeNode("llm_L", p50=1000, cost=0.002),
                    verifier=FakeNode("verifier", p50=300, cost=0.0001), claim_check=FakeNode("claim_check", p50=100))
    comp, _ = setup(cat)
    plan = comp.compile("T8", req()[0], POLICY)
    assert plan.est_latency_ms == pytest.approx(10 + 1000 + 300)
    assert plan.est_cost_usd == pytest.approx(0.0021)


async def test_parallel_branches_overlap() -> None:
    cat = catalogue(calc=FakeNode("calc", delay=0.2), rag_hybrid=FakeNode("rag_hybrid", delay=0.2))
    comp, runner = setup(cat)
    r, tr = req("What is the restocking fee and what is 18% GST on 4500?")
    t0 = time.perf_counter()
    res = await runner.run(comp.compile("T11", r, POLICY), r, tr, POLICY)
    assert res.status == "ok"
    assert time.perf_counter() - t0 < 0.45  # two 0.2 s branches overlapped, then gen + verify
    a, b = res.results["tool"], res.results["retrieve"]
    assert abs(a.started_at - b.started_at) < 0.05
    assert cat["calc"].seen[0]["expression"] == "what is 18% GST on 4500"  # type: ignore[attr-defined]


async def test_deadline_cancels_and_keeps_partial() -> None:
    cat = catalogue(llm_L=FakeNode("llm_L", delay=2.0))
    comp, runner = setup(cat)
    r, tr = req()
    pol = InferencePolicy(max_latency_ms=300, max_cost_usd=1.0)
    res = await runner.run(comp.compile("T8", r, pol), r, tr, pol)
    assert res.status == "deadline"
    assert res.outputs["retrieve"] == "rag_hybrid-out"
    assert any(x.status is NodeStatus.CANCELLED for x in tr.node_results)


async def test_budget_skip_heals_to_cheaper_node() -> None:
    cat = catalogue(llm_L=FakeNode("llm_L", cost=0.01), llm_M=FakeNode("llm_M", cost=0.0001))
    comp, runner = setup(cat)
    r, tr = req()
    pol = InferencePolicy(max_cost_usd=0.001)
    res = await runner.run(comp.compile("T7", r, pol), r, tr, pol)
    assert tr.node_results[0].status is NodeStatus.BUDGET_SKIP
    assert res.answer == "llm_M-out" and res.heals[0].replacement == "llm_M"


async def test_self_healing_keeps_upstream_results() -> None:
    rag = FakeNode("rag_hybrid")
    cat = catalogue(rag_hybrid=rag, llm_L=FakeNode("llm_L", fail=True))
    comp, runner = setup(cat)
    r, tr = req()
    res = await runner.run(comp.compile("T8", r, POLICY), r, tr, POLICY)
    assert res.status == "ok" and res.answer == "llm_M-out"
    heal = res.heals[0]
    assert (heal.failed, heal.replacement, heal.recovered) == ("llm_L", "llm_M", True)
    assert "retrieve" in heal.kept_upstream
    assert len(rag.seen) == 1  # retrieval was not re-run
    assert cat["llm_M"].seen[0]["evidence"] == "rag_hybrid-out"  # type: ignore[attr-defined]


async def test_healing_respects_privacy() -> None:
    cat = catalogue(llm_M_local=FakeNode("llm_M_local", fail=True))
    comp, runner = setup(cat)
    r, tr = req()
    pol = InferencePolicy(privacy=PrivacyLevel.LOCAL_ONLY)
    res = await runner.run(comp.compile("T3", r, pol), r, tr, pol)
    assert all(h.replacement not in CLOUD for h in res.heals)
    assert res.answer == "llm_S-out"


async def test_failed_tool_switches_generator_to_direct() -> None:
    cat = catalogue(calc=FakeNode("calc", fail=True))
    comp, runner = setup(cat)
    r, tr = req("what is 2+2")
    res = await runner.run(comp.compile("T1", r, POLICY), r, tr, POLICY)
    assert res.answer == "llm_M-out"
    assert any(h.reason.startswith("tool input failed") and h.recovered for h in res.heals)


async def test_checkers_skip_without_draft() -> None:
    cat = catalogue(llm_L=FakeNode("llm_L", fail=True), llm_M=FakeNode("llm_M", fail=True),
                    llm_M_local=FakeNode("llm_M_local", fail=True))
    comp, runner = setup(cat)
    r, tr = req()
    res = await runner.run(comp.compile("T8", r, POLICY), r, tr, POLICY)
    assert res.status == "failed"
    assert res.results["verify"].status is NodeStatus.SKIPPED


def test_budget_governor() -> None:
    g = BudgetGovernor(InferencePolicy(max_cost_usd=0.01, max_latency_ms=1000))
    assert g.check(NodeSpec("x", "llm", cost_prior_usd=0.005, latency_prior_ms=500)) is None
    g.charge(0.008)
    assert "cost" in (g.check(NodeSpec("x", "llm", cost_prior_usd=0.005)) or "")
    assert "latency" in (g.check(NodeSpec("x", "llm", latency_prior_ms=5000)) or "")


class _Inner:
    name, local, supports_logprobs = "cloud", False, False

    async def generate(self, messages: Any, **kw: Any) -> Any:
        return "ok"

    async def health(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


async def test_circuit_opens_fails_fast_and_recovers() -> None:
    br = CircuitBreaker("cloud", cooldown_s=0.05)
    p = GuardedProvider(_Inner(), br)
    p.fault = Fault("fail")
    for _ in range(6):
        with pytest.raises(ProviderError):
            await p.generate([])
    assert br.state is CircuitState.OPEN
    with pytest.raises(ProviderUnavailable, match="circuit open"):
        await p.generate([])
    p.fault = None
    await asyncio.sleep(0.06)
    assert await p.generate([]) == "ok"  # half-open probe succeeds
    assert br.state is CircuitState.CLOSED


def test_consecutive_timeouts_open_circuit() -> None:
    br = CircuitBreaker("x")
    for _ in range(3):
        br.record(False, timeout=True)
    assert br.state is CircuitState.OPEN


@pytest.mark.parametrize(
    ("text", "know", "arith"),
    [
        ("What is the restocking fee on a washing machine, and what is 18% GST on 4500?", 1, 1),
        ("Can I return a blender after 40 days?", 1, 0),
        ("What is 18.5% of 43,250?", 0, 1),
    ],
)
def test_clause_split(text: str, know: int, arith: int) -> None:
    cs = clauses.split(text)
    assert (len(cs.knowledge), len(cs.arithmetic)) == (know, arith)
