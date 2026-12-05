"""Compiler: template + request + policy -> validated, costed ``CompiledPlan``.

Steps
1. Copy the template (templates are never mutated).
2. Privacy: under ``local_only`` cloud LLM nodes are rewritten to the local
   medium model; nodes with no local equivalent (vision) make the plan
   infeasible. The model router independently filters cloud roles out of
   every fallback chain, so privacy holds even during failover.
3. Vision prefix: image inputs add a ``vlm`` node that feeds every
   generator's ``vision`` port. Retrieval has no dependency on it, so it runs
   speculatively in parallel on the raw question.
4. Compound queries: for T11 the clause splitter routes the arithmetic clause
   to the calculator and the knowledge clause to retrieval.
5. Modifiers: ``+verify`` appends a verifier, ``+claims`` a claim checker
   (adding retrieval if the template has none), ``+think`` raises the
   generator's reasoning effort.
6. Validate: every node exists in the catalogue, every edge endpoint exists,
   the graph is acyclic. Compute topological layers.
7. Estimate cost (sum of priors) and latency (critical path of p50 and p95
   priors) from the measured catalogue.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from justenough.core.errors import PolicyViolation
from justenough.core.policy import InferencePolicy
from justenough.core.types import NodeSpec, PrivacyLevel, Request
from justenough.planner import clauses
from justenough.planner.templates import TEMPLATES, Edge, PlanNode, Template

LOCAL_REWRITE = {"llm_M": "llm_M_local", "llm_L": "llm_M_local", "sc_M": "llm_M_local"}
NO_LOCAL = {"vlm"}
GENERATORS = ("llm_", "sc_")


class CompileError(ValueError):
    pass


@dataclass(slots=True)
class CompiledPlan:
    template_id: str
    arm: str
    nodes: dict[str, PlanNode]
    edges: list[Edge]
    output: str
    layers: list[list[str]]
    modifiers: tuple[str, ...] = ()
    why: list[str] = field(default_factory=list)
    est_cost_usd: float = 0.0
    est_latency_ms: float = 0.0
    est_latency_p95_ms: float = 0.0

    def parents(self, nid: str) -> list[Edge]:
        return [e for e in self.edges if e.dst == nid]

    def children(self, nid: str) -> list[Edge]:
        return [e for e in self.edges if e.src == nid]

    def describe(self) -> dict[str, Any]:
        return {
            "template": self.template_id,
            "arm": self.arm,
            "modifiers": list(self.modifiers),
            "layers": self.layers,
            "nodes": {k: v.node for k, v in self.nodes.items()},
            "est_cost_usd": round(self.est_cost_usd, 7),
            "est_latency_ms": round(self.est_latency_ms, 1),
            "est_latency_p95_ms": round(self.est_latency_p95_ms, 1),
            "why": self.why,
        }


def topo_layers(nodes: dict[str, PlanNode], edges: list[Edge]) -> list[list[str]]:
    indeg = dict.fromkeys(nodes, 0)
    for e in edges:
        indeg[e.dst] += 1
    layers: list[list[str]] = []
    ready = sorted(n for n, d in indeg.items() if d == 0)
    seen = 0
    while ready:
        layers.append(ready)
        seen += len(ready)
        nxt: list[str] = []
        for n in ready:
            for e in edges:
                if e.src == n:
                    indeg[e.dst] -= 1
                    if indeg[e.dst] == 0:
                        nxt.append(e.dst)
        ready = sorted(set(nxt))
    if seen != len(nodes):
        raise CompileError("graph has a cycle")
    return layers


class Compiler:
    def __init__(self, specs: dict[str, NodeSpec]) -> None:
        self.specs = specs

    def compile(
        self,
        template_id: str,
        request: Request,
        policy: InferencePolicy,
        modifiers: tuple[str, ...] | list[str] = (),
    ) -> CompiledPlan:
        try:
            tpl: Template = copy.deepcopy(TEMPLATES[template_id])
        except KeyError as exc:
            raise CompileError(f"unknown template {template_id!r}") from exc
        nodes = {n.id: n for n in tpl.nodes}
        edges = list(tpl.edges)
        why = [tpl.description]
        output = tpl.output

        if policy.privacy is PrivacyLevel.LOCAL_ONLY:
            for n in nodes.values():
                if n.node in NO_LOCAL:
                    raise PolicyViolation(f"{n.node} has no local equivalent under local_only privacy")
                if n.node in LOCAL_REWRITE:
                    why.append(f"privacy local_only: {n.node} -> {LOCAL_REWRITE[n.node]}")
                    n.node = LOCAL_REWRITE[n.node]
                    n.params.pop("reasoning_effort", None)

        gens = [nid for nid, n in nodes.items() if n.node.startswith(GENERATORS)]
        if request.images:
            if policy.privacy is PrivacyLevel.LOCAL_ONLY:
                raise PolicyViolation("image input needs the cloud VLM, which local_only forbids")
            nodes["see"] = PlanNode("see", "vlm")
            edges.extend(Edge("see", g, "vision") for g in gens)
            why.append("image input: VLM extraction feeds the generator; retrieval runs speculatively in parallel")

        if template_id == "T11":
            cs = clauses.split(request.text)
            if cs.arithmetic:
                nodes["tool"].static_inputs["expression"] = " ".join(cs.arithmetic)
            if cs.knowledge:
                nodes["retrieve"].static_inputs["query"] = " ".join(cs.knowledge)
            why.append(f"clause split: {len(cs.arithmetic)} arithmetic, {len(cs.knowledge)} knowledge clause(s)")

        out_node = nodes[output]
        for mod in modifiers:
            if mod == "+think" and out_node.node == "llm_M":
                out_node.params.update(reasoning_effort="medium", max_tokens=2048)
            elif mod == "+verify" and "verify" not in nodes:
                nodes["verify"] = PlanNode("verify", "verifier", optional=True)
                edges.append(Edge(output, "verify", "draft"))
                if "retrieve" in nodes:
                    edges.append(Edge("retrieve", "verify", "evidence"))
            elif mod == "+claims" and "claims" not in nodes:
                if "retrieve" not in nodes:
                    nodes["retrieve"] = PlanNode("retrieve", "rag_hybrid")
                    edges.append(Edge("retrieve", output, "evidence"))
                    out_node.params.setdefault("mode", "grounded")
                nodes["claims"] = PlanNode("claims", "claim_check", optional=True)
                edges += [Edge(output, "claims", "draft"), Edge("retrieve", "claims", "evidence")]
            elif mod == "+trusted":
                for n in nodes.values():
                    if n.node.startswith("rag_"):
                        n.params["trusted_only"] = True
            elif mod not in ("+think", "+verify", "+claims", "+trusted"):
                raise CompileError(f"unknown modifier {mod!r}")
            why.append(f"modifier {mod}")

        for n in nodes.values():
            if n.node not in self.specs:
                raise CompileError(f"node {n.node!r} is not in the catalogue")
        for e in edges:
            if e.src not in nodes or e.dst not in nodes:
                raise CompileError(f"edge {e} references a missing node")
        layers = topo_layers(nodes, edges)

        plan = CompiledPlan(template_id, tpl.arm, nodes, edges, output, layers, tuple(modifiers), why)
        self._estimate(plan)
        return plan

    def _estimate(self, plan: CompiledPlan) -> None:
        finish50: dict[str, float] = {}
        finish95: dict[str, float] = {}
        cost = 0.0
        for layer in plan.layers:
            for nid in layer:
                spec = self.specs[plan.nodes[nid].node]
                start50 = max((finish50[e.src] for e in plan.parents(nid)), default=0.0)
                start95 = max((finish95[e.src] for e in plan.parents(nid)), default=0.0)
                finish50[nid] = start50 + spec.latency_prior_ms
                finish95[nid] = start95 + max(spec.latency_p95_prior_ms, spec.latency_prior_ms)
                n_calls = float(plan.nodes[nid].params.get("n_max", 1)) if spec.kind == "modifier" else 1.0
                cost += spec.cost_prior_usd * n_calls
        plan.est_cost_usd = cost
        plan.est_latency_ms = max(finish50.values(), default=0.0)
        plan.est_latency_p95_ms = max(finish95.values(), default=0.0)
