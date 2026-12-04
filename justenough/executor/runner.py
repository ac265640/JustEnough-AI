"""Async DAG runner with budget governance and node-level self-healing.

Execution
    The compiled plan's topological layers run in order; nodes inside a layer
    run concurrently in an ``asyncio.TaskGroup``. Each node reads its inputs
    from upstream outputs by port, plus any static inputs the compiler bound
    (for example the clause split of a compound query).

Budget
    Before launch the ``BudgetGovernor`` may skip a node (``budget_skip``) to
    respect the policy's caps. The whole graph runs under a deadline equal to
    the remaining latency budget; when it passes, outstanding tasks are
    cancelled and the best partial result is kept (``status = "deadline"``).

Self-healing
    When a required node fails (after the router's own provider failover and
    circuit breakers), the runner replans that node only: it substitutes the
    next equivalent capability (``llm_L -> llm_M -> llm_M_local``,
    ``sc_M -> llm_M``, ``llm_S -> llm_M_local``) that the privacy policy allows
    and re-runs it with the same inputs. Every upstream result that already
    succeeded is kept. A generator whose tool input failed switches from tool
    mode to a direct answer on a stronger model. Each repair is recorded as a
    ``Heal`` on the result and emitted as a ``node_healed`` event.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from justenough.core.events import EventBus
from justenough.core.logging import get_logger
from justenough.core.policy import InferencePolicy
from justenough.core.types import NodeResult, NodeStatus, Request, Trace
from justenough.executor.budget import BudgetGovernor
from justenough.executor.meter import Meter
from justenough.nodes.base import Node, NodeContext
from justenough.planner.compiler import CompiledPlan
from justenough.planner.templates import PlanNode

log = get_logger(__name__)

SUBSTITUTES: dict[str, list[str]] = {
    "llm_L": ["llm_M", "llm_M_local"],
    "llm_M": ["llm_M_local"],
    "sc_M": ["llm_M", "llm_M_local"],
    "llm_S": ["llm_M_local", "llm_M"],
    "llm_M_local": ["llm_S"],
}
CLOUD_NODES = {"llm_M", "llm_L", "sc_M", "vlm"}


@dataclass(slots=True)
class Heal:
    node_id: str
    failed: str
    replacement: str | None
    reason: str
    recovered: bool
    kept_upstream: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "failed": self.failed, "replacement": self.replacement,
                "reason": self.reason, "recovered": self.recovered, "kept_upstream": self.kept_upstream}


@dataclass(slots=True)
class GraphResult:
    plan: CompiledPlan
    outputs: dict[str, Any] = field(default_factory=dict)
    results: dict[str, NodeResult] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    heals: list[Heal] = field(default_factory=list)
    status: str = "ok"  # ok | failed | deadline
    wall_ms: float = 0.0

    @property
    def answer(self) -> str | None:
        return as_text(self.outputs.get(self.plan.output))

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.results.values())

    @property
    def signals(self) -> dict[str, float]:
        """All node signals, prefixed by node id, plus the output node's unprefixed."""
        out: dict[str, float] = {}
        for nid, r in self.results.items():
            for k, v in r.signals.items():
                out[f"{nid}.{k}"] = v
                if nid == self.plan.output or k not in out:
                    out[k] = v
        return out


def as_text(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    for attr in ("answer", "text"):
        v = getattr(obj, attr, None)
        if isinstance(v, str) and v:
            return v
    return str(obj)


def port_value(port: str, obj: Any) -> Any:
    """Adapt an upstream output for a downstream port."""
    if port == "draft":
        return as_text(obj)
    return obj


class GraphRunner:
    def __init__(self, catalogue: dict[str, Node], meter: Meter, bus: EventBus | None = None, heal: bool = True) -> None:
        self.catalogue, self.meter, self.bus = catalogue, meter, bus
        self.heal = heal  # oracle labelling measures templates as-is, without node substitution

    def _emit(self, type_: str, trace: Trace, **data: Any) -> None:
        if self.bus:
            self.bus.emit(type_, trace.trace_id, **data)

    async def run(
        self,
        plan: CompiledPlan,
        request: Request,
        trace: Trace,
        policy: InferencePolicy,
        governor: BudgetGovernor | None = None,
        upstream: dict[str, Any] | None = None,
    ) -> GraphResult:
        gov = governor or BudgetGovernor(policy)
        res = GraphResult(plan)
        if upstream:
            res.outputs.update(upstream)
        t0 = time.perf_counter()
        self._emit("graph_started", trace, template=plan.template_id, layers=plan.layers)
        try:
            async with asyncio.timeout(max(gov.remaining_ms, 1.0) / 1000.0):
                for layer in plan.layers:
                    todo = [nid for nid in layer if nid not in res.outputs]
                    async with asyncio.TaskGroup() as tg:
                        for nid in todo:
                            tg.create_task(self._exec(nid, plan, request, trace, policy, gov, res))
        except TimeoutError:
            res.status = "deadline"
            log.warning("graph_deadline", trace_id=trace.trace_id, template=plan.template_id)
        out = res.results.get(plan.output)
        if res.status == "ok" and (out is None or not out.ok or res.outputs.get(plan.output) is None):
            res.status = "failed"
        res.wall_ms = (time.perf_counter() - t0) * 1000.0
        self._emit("graph_finished", trace, template=plan.template_id, status=res.status,
                   ms=round(res.wall_ms, 1), cost_usd=res.cost_usd, heals=len(res.heals))
        return res

    def _inputs(self, nid: str, plan: CompiledPlan, res: GraphResult) -> tuple[dict[str, Any], list[str]]:
        inputs: dict[str, Any] = {}
        missing: list[str] = []
        for e in plan.parents(nid):
            if res.outputs.get(e.src) is not None:
                inputs[e.port] = port_value(e.port, res.outputs[e.src])
            else:
                missing.append(e.port)
        inputs.update(plan.nodes[nid].static_inputs)
        return inputs, missing

    async def _run_one(
        self, nid: str, pn: PlanNode, node_name: str, request: Request, trace: Trace,
        policy: InferencePolicy, gov: BudgetGovernor, inputs: dict[str, Any], params: dict[str, Any],
    ) -> NodeResult:
        node = self.catalogue[node_name]
        calls = float(params.get("n_max", 1)) if node.spec.kind == "modifier" else 1.0
        if reason := gov.check(node.spec, calls):
            r = NodeResult(node_id=nid, node_type=node.spec.kind, status=NodeStatus.BUDGET_SKIP, error=reason,
                           started_at=time.time())
            trace.node_results.append(r)
            self._emit("node_skipped", trace, node_id=nid, node=node_name, reason=reason)
            return r
        ctx = NodeContext(request=request, trace=trace, meter=self.meter, policy=policy, inputs=inputs, params=params,
                          budget_cost_usd=gov.remaining_usd, budget_ms=gov.remaining_ms)
        r = await node.run(ctx, node_id=nid)
        gov.charge(r.cost_usd)
        return r

    async def _exec(
        self, nid: str, plan: CompiledPlan, request: Request, trace: Trace,
        policy: InferencePolicy, gov: BudgetGovernor, res: GraphResult,
    ) -> None:
        pn = plan.nodes[nid]
        inputs, missing = self._inputs(nid, plan, res)
        params = dict(pn.params)
        node_name = pn.node

        # A generator meant to phrase a tool result has nothing to phrase: answer directly instead.
        if self.heal and "tool_result" in missing and params.get("mode") == "tool":
            new = "llm_M_local" if not policy.allow_cloud else "llm_M"
            res.heals.append(Heal(nid, node_name, new, "tool input failed; answer directly", True,
                                  [k for k in res.outputs if k != nid]))
            self._emit("node_healed", trace, node_id=nid, failed=node_name, replacement=new, reason="tool input failed")
            node_name, params["mode"] = new, "direct"

        if "draft" in missing:
            # Checkers (verifier, claim check) have nothing to check without a draft.
            r = NodeResult(node_id=nid, node_type=self.catalogue[node_name].spec.kind, status=NodeStatus.SKIPPED,
                           error="missing input: draft", started_at=time.time())
            trace.node_results.append(r)
            self._emit("node_skipped", trace, node_id=nid, node=node_name, reason=r.error)
            res.results[nid], res.skipped[nid] = r, r.error or ""
            res.outputs.setdefault(nid, None)
            return

        r = await self._run_one(nid, pn, node_name, request, trace, policy, gov, inputs, params)
        # Heal required nodes that failed, and required nodes the budget skipped
        # (substitutes are cheaper and faster, so they may fit where the original did not).
        if self.heal and not r.ok and not pn.optional:
            for sub in SUBSTITUTES.get(node_name, []):
                if sub not in self.catalogue or (sub in CLOUD_NODES and not policy.allow_cloud):
                    continue
                sub_params = {k: v for k, v in params.items() if k in ("mode", "max_tokens")}
                kept = [k for k, v in res.outputs.items() if v is not None]
                r2 = await self._run_one(f"{nid}~{sub}", pn, sub, request, trace, policy, gov, inputs, sub_params)
                heal = Heal(nid, node_name, sub, r.error or r.status.value, r2.ok, kept)
                res.heals.append(heal)
                self._emit("node_healed", trace, **heal.as_dict())
                log.info("node_healed", trace_id=trace.trace_id, **heal.as_dict())
                if r2.ok:
                    r = r2
                    break
            else:
                if not any(h.node_id == nid and h.recovered for h in res.heals):
                    res.heals.append(Heal(nid, node_name, None, r.error or r.status.value, False))

        res.results[nid] = r
        if r.ok:
            res.outputs[nid] = r.output
        else:
            res.skipped[nid] = r.error or r.status.value
            res.outputs.setdefault(nid, None)
