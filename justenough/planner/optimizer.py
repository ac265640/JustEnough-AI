"""Adaptive Inference Optimizer: pick the graph with the best expected utility.

For every request the optimizer

1. **generates candidates** from the need vector: a tool graph when a tool
   fits, small / medium / thinking / strong models, grounded graphs when a
   knowledge base is in scope, the compound tool + retrieval graph (T11) when
   both tool and information need are above 0.6, a hedged small + retrieval
   graph when the estimate is uncertain (0.40 to 0.65), and a verified
   variant for high-risk requests;
2. **evaluates each counterfactually**: predicted success from the need
   estimator, cost and p50 / p95 latency from the compiled plan and the
   measured catalogue;
3. **applies hard constraints** (cost cap, p95 latency cap, privacy). A
   rejected candidate is kept with its reason for the "routes not taken" view;
4. **maximises cascade-aware expected utility**::

       E[U] = p * V(risk) - lc * cost - lt * latency_s
              + (1 - p) * max(0, rescue)          # cascade term

   where ``rescue`` is the net utility of the best feasible *stronger*
   candidate, discounted by the chance the gate catches the failure. A cheap
   first attempt is worth more when a good repair exists behind it.

Everything here is arithmetic over cached numbers: no model is called, so
what-if re-planning under another policy is the same call with a different
policy and takes well under a millisecond per candidate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from justenough.core.errors import PolicyViolation
from justenough.core.policy import InferencePolicy
from justenough.core.types import Request, RiskClass
from justenough.estimator.model import Estimate
from justenough.planner.compiler import CompiledPlan, CompileError, Compiler

# Value of a correct answer, in utility units (1 unit = what a policy's
# lambda_cost says one unit of spend is worth). Scaled by policy.value_scale.
RISK_VALUE = {RiskClass.LOW: 1.0, RiskClass.MEDIUM: 2.0, RiskClass.HIGH: 5.0}
# Probability that the reliability gate flags a wrong first answer, so the
# controller can repair it. Refined from replay in Phase 8.
GATE_CATCH = 0.7
TOOL_TEMPLATE = {"calc": "T1", "datetime_units": "T1d", "mock_db": "T1db"}
# Templates without their own oracle labels borrow a proxy's prediction
# (documented, and replaced as soon as labels exist).
PROXY = {"T2h": ("T2",), "T6": ("T5", "T3"), "T7": ("T5", "T3"), "T8": ("T4",), "T11": ("T4",)}
STRENGTH = {"T1": 0, "T1d": 0, "T1db": 0, "T2": 1, "T2h": 1, "T3": 2, "T4": 2, "T5": 3, "T6": 3, "T7": 4, "T8": 5, "T11": 5}


@dataclass(slots=True)
class Candidate:
    template: str
    modifiers: tuple[str, ...]
    p: float
    p_source: str
    cost: float
    lat_ms: float
    lat_p95_ms: float
    utility: float = 0.0
    direct_utility: float = 0.0
    feasible: bool = True
    reason: str | None = None
    plan: CompiledPlan | None = None

    @property
    def key(self) -> str:
        return self.template + "".join(self.modifiers)

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.key, "p_success": round(self.p, 4), "p_source": self.p_source, "est_cost_usd": round(self.cost, 7),
            "est_latency_ms": round(self.lat_ms, 1), "est_latency_p95_ms": round(self.lat_p95_ms, 1),
            "utility": round(self.utility, 4), "feasible": self.feasible, "rejected_because": self.reason,
        }


@dataclass(slots=True)
class Decision:
    chosen: Candidate
    candidates: list[Candidate]
    policy: str
    ms: float
    why: list[str] = field(default_factory=list)

    @property
    def rejected(self) -> list[Candidate]:
        return [c for c in self.candidates if c is not self.chosen]

    def as_dict(self) -> dict[str, Any]:
        return {"chosen": self.chosen.as_dict(), "policy": self.policy, "planner_ms": round(self.ms, 3), "why": self.why,
                "routes_not_taken": [c.as_dict() for c in sorted(self.rejected, key=lambda c: -c.utility)]}


def candidate_routes(est: Estimate, has_kb: bool) -> list[tuple[str, tuple[str, ...]]]:
    n = est.need
    out: list[tuple[str, tuple[str, ...]]] = []
    if n.tool_type in TOOL_TEMPLATE:
        out.append((TOOL_TEMPLATE[n.tool_type], ()))
    out += [("T2", ()), ("T3", ()), ("T5", ()), ("T7", ())]
    if n.reasoning >= 0.5:
        out.append(("T6", ()))
    if has_kb:
        out += [("T4", ()), ("T8", ())]
        if 0.40 <= n.uncertainty <= 0.65:
            out.append(("T2h", ()))
        if n.tool_type == "calc" and n.tool >= 0.6 and n.info_dependency >= 0.6:
            out.append(("T11", ()))
    if n.risk_class is RiskClass.HIGH:
        out.append(("T7", ("+verify",)))
        if has_kb:
            out.append(("T4", ("+verify",)))
    return out


def predicted_p(est: Estimate, template: str, modifiers: tuple[str, ...]) -> tuple[float, str]:
    p = est.p_success
    if template in p:
        base, src = p[template], "estimator"
    elif template in PROXY and any(t in p for t in PROXY[template]):
        base = max(p[t] for t in PROXY[template] if t in p)
        src = "proxy:" + "/".join(t for t in PROXY[template] if t in p)
    else:
        base, src = 0.5, "uninformed prior"
    if "+verify" in modifiers:
        src += "+verify"  # the verifier changes acceptance, not the draft; its value is realised by the gate
    return base, src


class Optimizer:
    def __init__(self, compiler: Compiler, gate_catch: float = GATE_CATCH) -> None:
        self.compiler = compiler
        self.gate_catch = gate_catch

    def _direct(self, c: Candidate, v: float, pol: InferencePolicy) -> float:
        return c.p * v - pol.lambda_cost * c.cost - pol.lambda_latency * c.lat_ms / 1000.0

    def plan(self, request: Request, est: Estimate, policy: InferencePolicy, *, has_kb: bool,
             allowed: set[str] | None = None) -> Decision:
        """``allowed`` restricts candidates to these routes (offline simulation over labelled templates)."""
        t0 = time.perf_counter()
        v = RISK_VALUE[est.need.risk_class] * policy.value_scale
        cands: list[Candidate] = []
        seen: set[str] = set()
        for tpl, mods in candidate_routes(est, has_kb):
            if tpl + "".join(mods) in seen or (allowed is not None and tpl + "".join(mods) not in allowed):
                continue
            seen.add(tpl + "".join(mods))
            p, src = predicted_p(est, tpl, mods)
            try:
                plan = self.compiler.compile(tpl, request, policy, mods)
            except (PolicyViolation, CompileError) as exc:
                cands.append(Candidate(tpl, mods, p, src, 0.0, 0.0, 0.0, -1e9, -1e9, False, f"privacy/compile: {exc}"))
                continue
            c = Candidate(tpl, mods, p, src, plan.est_cost_usd, plan.est_latency_ms, plan.est_latency_p95_ms, plan=plan)
            if c.cost > policy.max_cost_usd:
                c.feasible, c.reason = False, f"cost {c.cost:.6f} > cap {policy.max_cost_usd}"
            elif c.lat_p95_ms > policy.max_latency_ms:
                c.feasible, c.reason = False, f"p95 latency {c.lat_p95_ms:.0f} ms > cap {policy.max_latency_ms:.0f} ms"
            c.direct_utility = self._direct(c, v, policy)
            cands.append(c)

        feasible = [c for c in cands if c.feasible]
        for c in feasible:
            stronger = [r for r in feasible if STRENGTH.get(r.template, 0) > STRENGTH.get(c.template, 0) and r.p > c.p]
            rescue = max((r.direct_utility for r in stronger), default=0.0)
            c.utility = c.direct_utility + (1.0 - c.p) * self.gate_catch * max(0.0, rescue)
        for c in cands:
            if not c.feasible and c.utility > -1e8:
                c.utility = c.direct_utility
        why: list[str] = []
        if feasible:
            chosen = max(feasible, key=lambda c: (c.utility, -c.cost))
            why.append(f"highest expected utility {chosen.utility:.3f} among {len(feasible)} feasible routes")
        else:
            # Nothing satisfies the caps: fall back to the cheapest compilable route and say so.
            compilable = [c for c in cands if c.plan is not None] or cands
            chosen = min(compilable, key=lambda c: (c.cost, c.lat_p95_ms))
            why.append("no route satisfies every cap; running the cheapest compilable route")
        n = est.need
        why.append(f"need: reasoning {n.reasoning:.2f}, info {n.info_dependency:.2f}, tool {n.tool:.2f} ({n.tool_type}), "
                   f"risk {n.risk_class.value}, uncertainty {n.uncertainty:.2f}")
        return Decision(chosen, cands, policy.name, (time.perf_counter() - t0) * 1000.0, why)

    def what_if(self, request: Request, est: Estimate, policies: list[InferencePolicy], *, has_kb: bool) -> dict[str, Decision]:
        """Re-plan the same request under other policies. No model is called."""
        return {p.name: self.plan(request, est, p, has_kb=has_kb) for p in policies}
