"""Graph templates: parameterised DAG skeletons over catalogue nodes.

A template names its nodes (``PlanNode``: an id, a catalogue node name,
params, static inputs) and its edges (``src_id -> dst_id.port``). The
compiler instantiates a template for one request: it adds the vision prefix
for image inputs, applies modifiers (``+verify``, ``+claims``, ``+think``),
rewrites roles for the privacy level and validates the result.

Every template maps to one of six **macro-arms** used by the bandit and the
UI: ``cache/tool``, ``small``, ``rag+medium``, ``medium+think/sc``,
``strong`` and ``strong+verify``.

Output ports by node kind (what a downstream edge receives):
    rag_hybrid -> evidence      calc/datetime_units/mock_db -> tool_result
    llm_* / sc_* -> draft       vlm -> vision
    verifier -> verdict         claim_check -> claims       cache -> cached
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MACRO_ARMS = ("cache/tool", "small", "rag+medium", "medium+think/sc", "strong", "strong+verify")


@dataclass(slots=True)
class PlanNode:
    id: str
    node: str  # catalogue name, e.g. "llm_M", "rag_hybrid"
    params: dict[str, Any] = field(default_factory=dict)
    static_inputs: dict[str, Any] = field(default_factory=dict)
    optional: bool = False  # failure does not fail the graph


@dataclass(slots=True)
class Edge:
    src: str
    dst: str
    port: str  # input port name on dst


@dataclass(slots=True)
class Template:
    id: str
    name: str
    arm: str
    nodes: list[PlanNode]
    edges: list[Edge]
    output: str  # id of the node whose result is the answer
    description: str = ""
    needs_evidence: bool = False

    def node(self, nid: str) -> PlanNode:
        for n in self.nodes:
            if n.id == nid:
                return n
        raise KeyError(nid)


def N(id: str, node: str, optional: bool = False, **params: Any) -> PlanNode:
    return PlanNode(id, node, params, optional=optional)


def E(src: str, dst: str, port: str) -> Edge:
    return Edge(src, dst, port)


def _tool_then_small(tid: str, tool: str, desc: str) -> Template:
    return Template(
        tid, f"{tool}_then_small", "cache/tool",
        [N("tool", tool), N("phrase", "llm_S", mode="tool", max_tokens=160)],
        [E("tool", "phrase", "tool_result")],
        output="phrase", description=desc,
    )


TEMPLATES: dict[str, Template] = {
    t.id: t
    for t in [
        Template("T0", "cache", "cache/tool", [N("cache", "cache")], [], "cache", "Serve a gated answer from the conservative cache"),
        _tool_then_small("T1", "calc", "Exact arithmetic, phrased by the small model"),
        _tool_then_small("T1d", "datetime_units", "Date and unit maths, phrased by the small model"),
        _tool_then_small("T1db", "mock_db", "Typed enterprise API call, phrased by the small model"),
        Template("T2", "small_direct", "small", [N("gen", "llm_S")], [], "gen", "Small local model answers directly"),
        Template(
            "T2h", "small_hedged", "small",
            [N("gen", "llm_S"), N("retrieve", "rag_hybrid", optional=True)],
            [], "gen",
            "Hedge: small model answers while retrieval runs in parallel, so a grounded repair is ready if the gate rejects",
        ),
        Template("T3", "medium_direct", "rag+medium", [N("gen", "llm_M")], [], "gen", "Medium cloud model answers directly"),
        Template(
            "T4", "rag_medium", "rag+medium",
            [N("retrieve", "rag_hybrid"), N("gen", "llm_M", mode="grounded")],
            [E("retrieve", "gen", "evidence")], "gen", "Hybrid retrieval, grounded medium answer", needs_evidence=True,
        ),
        Template(
            "T5", "medium_think", "medium+think/sc",
            [N("gen", "llm_M", reasoning_effort="medium", max_tokens=2048)], [], "gen", "Medium model with a thinking budget",
        ),
        Template("T6", "medium_sc", "medium+think/sc", [N("gen", "sc_M", n_max=5)], [], "gen", "Adaptive self-consistency on the medium model"),
        Template("T7", "strong_direct", "strong", [N("gen", "llm_L")], [], "gen", "Strong cloud model answers directly"),
        Template(
            "T8", "rag_strong_verified", "strong+verify",
            [N("retrieve", "rag_hybrid"), N("gen", "llm_L", mode="grounded"),
             N("verify", "verifier", optional=True), N("claims", "claim_check", optional=True)],
            [E("retrieve", "gen", "evidence"), E("gen", "verify", "draft"), E("retrieve", "verify", "evidence"),
             E("gen", "claims", "draft"), E("retrieve", "claims", "evidence")],
            "gen", "Retrieval, strong grounded answer, then verifier and claim check in parallel", needs_evidence=True,
        ),
        Template(
            "T11", "tool_rag_reason", "strong+verify",
            [N("tool", "calc", optional=True), N("retrieve", "rag_hybrid"), N("gen", "llm_L", mode="grounded"),
             N("verify", "verifier", optional=True)],
            [E("tool", "gen", "tool_result"), E("retrieve", "gen", "evidence"), E("gen", "verify", "draft"),
             E("retrieve", "verify", "evidence")],
            "gen", "Compound query: calculator and retrieval branches in parallel, merged by the strong model, verified",
            needs_evidence=True,
        ),
    ]
}

MODIFIERS = ("+verify", "+claims", "+think")


def arm_of(template_id: str) -> str:
    return TEMPLATES[template_id].arm
