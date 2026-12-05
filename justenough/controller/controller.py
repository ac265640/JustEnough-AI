"""Runtime controller (Brain 2): gate, diagnose, repair at the margin, or abstain.

    plan (optimizer) -> run -> P(correct) (reliability engine)
        -> accept if P >= tau(alpha)                       [LTT-calibrated gate]
        -> else diagnose -> price repairs -> best dU per unit of spend
             -> run the repair, reusing every result that worked
             -> loop until accepted, no repair has positive marginal
                utility, the budget is spent, or the step limit is hit
        -> abstain (if the policy allows) or return best-so-far, flagged

Every replan is logged with its reason, the expected gain predicted before
running it, and the actual outcome measured after, so the controller's
predictions can be audited ("predicted vs actual").

``MarginalCompute`` is pure arithmetic over predicted numbers and is shared
by the live controller and the offline replay in ``bench.replay_controller``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from justenough.controller.diagnoser import Diagnosis, Repair, diagnose
from justenough.controller.gate import GateFit
from justenough.core.config import REPO_ROOT
from justenough.core.logging import get_logger
from justenough.core.policy import InferencePolicy
from justenough.core.types import Request, Trace
from justenough.estimator.model import Estimate
from justenough.planner.optimizer import RISK_VALUE, predicted_p

log = get_logger(__name__)
GATES_FILE = REPO_ROOT / "artifacts" / "gates.json"
MAX_STEPS = 3
# Re-using the draft and evidence makes a targeted repair more likely to land
# than a cold regeneration on the same route (applied as a floor on P(after)).
# design priors, not measured; "requery" reruns retrieval without untrusted documents
KIND_LIFT = {"partial": 0.05, "handoff": 0.05, "requery": 0.05, "extend": 0.0, "regenerate": 0.0}


@dataclass(slots=True)
class ReplanRecord:
    step: int
    diagnosis: str
    evidence: str
    repair: str
    p_before: float
    expected_p_after: float
    expected_gain: float
    est_cost_usd: float
    actual_p_after: float | None = None
    actual_cost_usd: float | None = None
    accepted_after: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in self.__slots__:  # type: ignore[attr-defined]
            v = getattr(self, k)
            out[k] = round(v, 5) if isinstance(v, float) else v
        return out


@dataclass(slots=True)
class PricedRepair:
    repair: Repair
    p_after: float
    cost: float
    lat_ms: float
    gain: float
    score: float


class MarginalCompute:
    """Prices repairs: expected utility gain per unit of (cost + latency) penalty."""

    def __init__(self, compiler: Any) -> None:
        self.compiler = compiler

    def price(self, repairs: list[Repair], est: Estimate, p_now: float, request: Request, policy: InferencePolicy,
              spent_usd: float, spent_ms: float) -> list[PricedRepair]:
        v = RISK_VALUE[est.need.risk_class] * policy.value_scale
        out = []
        for r in repairs:
            try:
                plan = self.compiler.compile(r.route, request, policy, r.modifiers)
            except Exception:
                continue
            cost, lat = plan.est_cost_usd, plan.est_latency_ms
            if r.kind in ("partial", "handoff"):
                # Retrieval and tools are reused, so only the generator is paid again.
                cost = sum(self.compiler.specs[n.node].cost_prior_usd for n in plan.nodes.values() if n.node.startswith("llm_"))
            if spent_usd + cost > policy.max_cost_usd or spent_ms + lat > policy.max_latency_ms:
                continue
            p_after, _ = predicted_p(est, r.route, r.modifiers)
            p_after = max(p_after, min(0.99, p_now + KIND_LIFT[r.kind])) if r.kind != "regenerate" else p_after
            penalty = policy.lambda_cost * cost + policy.lambda_latency * lat / 1000.0
            gain = (p_after - p_now) * v - penalty
            out.append(PricedRepair(r, p_after, cost, lat, gain, gain / (penalty + 0.01)))
        return sorted(out, key=lambda x: -x.score)

    def choose(self, priced: list[PricedRepair]) -> PricedRepair | None:
        best = priced[0] if priced else None
        return best if best is not None and best.gain > 0 else None


def load_gates(path: Path = GATES_FILE) -> dict[float, GateFit]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {float(a): GateFit(float(a), g["delta"], g["tau"], g["n_accepted"], g["n_errors"], g["p_value"], g["certified"])
            for a, g in raw.items()}


def gate_for(gates: dict[float, GateFit], alpha: float) -> GateFit | None:
    """The fitted gate for the largest calibrated alpha not above the policy's (never looser)."""
    ok = [a for a in gates if a <= alpha + 1e-9]
    return gates[max(ok)] if ok else (gates[min(gates)] if gates else None)


@dataclass(slots=True)
class ControllerResult:
    answer: str | None
    accepted: bool
    abstained: bool
    p_correct: float
    route: str
    replans: list[ReplanRecord] = field(default_factory=list)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    decision: dict[str, Any] = field(default_factory=dict)
    estimate: dict[str, Any] = field(default_factory=dict)
    tau: float | None = None
    plans: list[dict[str, Any]] = field(default_factory=list)


def plan_graph(plan: Any, step: int, label: str) -> dict[str, Any]:
    """Nodes and edges of an executed plan, for the live DAG view."""
    return {"step": step, "label": label, "template": plan.template_id, "layers": plan.layers,
            "nodes": [{"id": nid, "node": n.node, "optional": n.optional} for nid, n in plan.nodes.items()],
            "edges": [{"src": e.src, "dst": e.dst, "port": e.port} for e in plan.edges], "output": plan.output}


class Controller:
    """The live controller. Built by the gateway from a started Runtime and trained artefacts."""

    def __init__(self, rt: Any, estimator: Any, optimizer: Any, fusion: Any, gates: dict[float, GateFit]) -> None:
        self.rt, self.estimator, self.optimizer, self.fusion, self.gates = rt, estimator, optimizer, fusion, gates
        self.mco = MarginalCompute(rt.compiler)
        self.learner: Any = None  # set by the Engine; its bandit corrects the estimator with live outcomes

    async def handle(self, request: Request, policy: InferencePolicy, kb: str | None, trace: Trace) -> ControllerResult:
        from justenough.estimator.features import RequestView
        from justenough.executor.budget import BudgetGovernor
        from justenough.nodes.embed import get_embedder

        t0 = time.perf_counter()
        vec = get_embedder().encode(request.text)
        est: Estimate = self.estimator.estimate(RequestView(request.text, bool(request.images), kb), vec)
        if self.learner is not None:
            # Bandit correction: p = (1 - w) p_estimator + w posterior, w = n_live / (n_live + n0).
            # Cells with no live evidence leave the estimate untouched; a disabled learner returns it as is.
            est.p_success = self.learner.adjust(vec, est.p_success)
        decision = self.optimizer.plan(request, est, policy, has_kb=kb is not None)
        gate = gate_for(self.gates, policy.alpha)
        tau = gate.tau if gate and gate.certified else 1.0
        gov = BudgetGovernor(policy)
        plan = decision.chosen.plan
        route = decision.chosen.template
        res = await self.rt.runner.run(plan, request, trace, policy, gov)
        plans = [plan_graph(plan, 0, "initial plan")]
        best = (res.answer, self._p(res, route, est))
        replans: list[ReplanRecord] = []
        for step in range(1, MAX_STEPS + 1):
            p_now = best[1]
            if best[0] and p_now >= tau:
                break
            diag: Diagnosis = diagnose(route, res.signals, est.need, has_kb=kb is not None,
                                       tool_failed=any(r.node_type in ("calc", "mock_db", "datetime_units") and not r.ok
                                                       for r in res.results.values()))
            spent_ms = (time.perf_counter() - t0) * 1000.0
            choice = self.mco.choose(self.mco.price(diag.repairs, est, p_now, request, policy, gov.spent_usd, spent_ms))
            if choice is None:
                break
            rec = ReplanRecord(step, diag.label, diag.evidence, choice.repair.key, p_now, choice.p_after, choice.gain, choice.cost)
            new_plan = self.rt.compiler.compile(choice.repair.route, request, policy, choice.repair.modifiers)
            upstream: dict[str, Any] = {}
            if choice.repair.kind in ("partial", "handoff", "extend"):
                gen = new_plan.nodes[new_plan.output]
                if choice.repair.kind == "extend":
                    gen.params["max_tokens"] = int(gen.params.get("max_tokens", 512)) * 2
                else:
                    gen.params["mode"] = "handoff"
                    gen.static_inputs.update(draft=best[0] or "", diagnosis=f"{diag.label}: {diag.evidence}")
                upstream = {k: v for k, v in res.outputs.items() if k in new_plan.nodes and k != new_plan.output}
            res = await self.rt.runner.run(new_plan, request, trace, policy, gov, upstream=upstream)
            plans.append(plan_graph(new_plan, step, f"repair: {choice.repair.key} ({diag.label})"))
            route = choice.repair.route
            p_new = self._p(res, route, est)
            rec.actual_p_after, rec.actual_cost_usd = p_new, res.cost_usd
            rec.accepted_after = bool(res.answer) and p_new >= tau
            replans.append(rec)
            log.info("replan", trace_id=trace.trace_id, **{k: getattr(rec, k) for k in ("diagnosis", "repair", "expected_p_after")},
                     actual=p_new)
            if res.answer and p_new >= best[1]:
                best = (res.answer, p_new)
        accepted = bool(best[0]) and best[1] >= tau
        abstained = not accepted and policy.allow_abstain
        return ControllerResult(
            answer=None if abstained else best[0], accepted=accepted, abstained=abstained, p_correct=best[1], route=route,
            replans=replans, cost_usd=trace.total_cost_usd, latency_ms=(time.perf_counter() - t0) * 1000.0,
            decision=decision.as_dict(), estimate=est.as_dict(), tau=tau, plans=plans,
        )

    def _p(self, res: Any, route: str, est: Estimate) -> float:
        if not res.answer:
            return 0.0
        prior, _ = predicted_p(est, route, ())
        return float(self.fusion.p_correct(res.signals, route, prior))
