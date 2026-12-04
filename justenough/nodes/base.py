"""Node protocol and the context every node receives.

A node is one typed capability from the catalogue (a tool, a retriever, a
model tier, a checker). Nodes are pure with respect to the graph: they read
their inputs from ``NodeContext.inputs`` (upstream outputs keyed by port
name), do one job, and return a metered ``NodeResult``. All metering goes
through ``Meter.node`` so standalone runs, graph runs and benchmarks share
one code path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from justenough.core.policy import InferencePolicy
from justenough.core.types import NodeResult, NodeSpec, NodeStatus, Request, Trace
from justenough.executor.meter import Meter


@dataclass(slots=True)
class NodeContext:
    request: Request
    trace: Trace
    meter: Meter
    policy: InferencePolicy = field(default_factory=InferencePolicy)
    inputs: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    budget_cost_usd: float = float("inf")
    budget_ms: float = float("inf")

    @classmethod
    def standalone(cls, text: str, meter: Meter, **kw: Any) -> NodeContext:
        req = Request(text=text)
        return cls(request=req, trace=Trace(trace_id=req.trace_id, request=req), meter=meter, **kw)

    def inp(self, port: str, default: Any = None) -> Any:
        return self.inputs.get(port, default)


class Node(ABC):
    spec: NodeSpec

    def __init__(self, spec: NodeSpec) -> None:
        self.spec = spec

    @property
    def name(self) -> str:
        return self.spec.name

    async def run(self, ctx: NodeContext, node_id: str | None = None) -> NodeResult:
        """Run the node under the meter. Errors are recorded, not raised."""
        nid = node_id or self.spec.name
        handle: Any = None
        try:
            async with ctx.meter.node(
                ctx.trace,
                nid,
                self.spec.kind,
                provider=self.spec.provider,
                model=self.spec.model,
                local=self.spec.local,
            ) as m:
                handle = m
                await self._run(ctx, m)
        except Exception:
            pass  # status and error already captured by the meter
        # Read the result from this call's own handle: with parallel branches
        # the trace's last entry may belong to a sibling node.
        return handle.result  # type: ignore[no-any-return]

    @abstractmethod
    async def _run(self, ctx: NodeContext, m: Any) -> None:
        """Do the work and call ``m.record(...)`` / ``m.record_gen(...)``."""


def skipped(node_id: str, node_type: str, reason: str) -> NodeResult:
    return NodeResult(node_id=node_id, node_type=node_type, status=NodeStatus.SKIPPED, error=reason)
