"""Core typed objects shared by every layer of the engine.

Two conventions:

* Pydantic models are used where data crosses a trust boundary (the gateway,
  config files, persisted JSON). They validate.
* Slotted dataclasses are used on the hot path (node results, plans, traces).
  They are cheap to construct and do not validate.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

# --------------------------------------------------------------------------- enums


class Modality(StrEnum):
    TEXT = "text"
    IMAGE = "image"


class RiskClass(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PrivacyLevel(StrEnum):
    """Ordered from least to most restrictive."""

    PUBLIC = "public"
    INTERNAL = "internal"
    PII_REDACT = "pii_redact"
    LOCAL_ONLY = "local_only"

    @property
    def allows_cloud(self) -> bool:
        return self is not PrivacyLevel.LOCAL_ONLY

    @property
    def rank(self) -> int:
        return list(PrivacyLevel).index(self)


class NodeStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"
    BUDGET_SKIP = "budget_skip"
    CACHED = "cached"
    CANCELLED = "cancelled"


NodeKind = Literal[
    "llm", "tool", "retrieval", "vision", "verifier", "claim_check", "cache", "modifier"
]

Role = Literal["S", "M", "M_local", "L", "verifier", "vlm", "embed", "nli"]


def new_trace_id() -> str:
    return f"tr_{uuid.uuid4().hex[:20]}"


# --------------------------------------------------------------------------- messages


@dataclass(slots=True)
class ImagePart:
    data: bytes
    mime: str = "image/png"


@dataclass(slots=True)
class Msg:
    role: Literal["system", "user", "assistant"]
    content: str
    images: list[ImagePart] = field(default_factory=list)


@dataclass(slots=True)
class Request:
    """A normalised inbound request, independent of the wire format."""

    text: str
    images: list[ImagePart] = field(default_factory=list)
    history: list[Msg] = field(default_factory=list)
    system: str | None = None
    caller_id: str = "anonymous"
    preset: str = "balanced"
    trace_id: str = field(default_factory=new_trace_id)
    received_at: float = field(default_factory=time.time)

    @property
    def modality(self) -> Modality:
        return Modality.IMAGE if self.images else Modality.TEXT


# --------------------------------------------------------------------------- need vector


@dataclass(slots=True)
class NeedVector:
    reasoning: float = 0.0
    info_dependency: float = 0.0
    tool: float = 0.0
    tool_type: str | None = None
    modality: Modality = Modality.TEXT
    risk: float = 0.0
    risk_class: RiskClass = RiskClass.LOW
    uncertainty: float = 0.0
    privacy: PrivacyLevel = PrivacyLevel.PUBLIC

    def as_dict(self) -> dict[str, Any]:
        return {
            "reasoning": round(self.reasoning, 3),
            "info_dependency": round(self.info_dependency, 3),
            "tool": round(self.tool, 3),
            "tool_type": self.tool_type,
            "modality": self.modality.value,
            "risk": round(self.risk, 3),
            "risk_class": self.risk_class.value,
            "uncertainty": round(self.uncertainty, 3),
            "privacy": self.privacy.value,
        }


# --------------------------------------------------------------------------- catalogue


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Static description of one capability in the catalogue."""

    name: str
    kind: NodeKind
    inputs: tuple[str, ...] = ("text",)
    outputs: tuple[str, ...] = ("text",)
    role: str | None = None
    provider: str | None = None
    model: str | None = None
    cost_prior_usd: float = 0.0
    latency_prior_ms: float = 0.0
    latency_p95_prior_ms: float = 0.0
    supports_logprobs: bool = False
    local: bool = True
    max_concurrency: int = 4
    timeout_ms: int = 30_000


# --------------------------------------------------------------------------- generation


@dataclass(slots=True)
class TokenLogprob:
    token: str
    logprob: float


@dataclass(slots=True)
class GenResult:
    """What a provider returns for one generation call."""

    text: str
    model: str
    provider: str
    tokens_in: int = 0
    tokens_out: int = 0
    finish_reason: str = "stop"
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    logprobs: list[TokenLogprob] | None = None
    load_ms: float | None = None  # local model load time (cold start), if reported
    reasoning_tokens: int = 0  # hidden thinking tokens, included in tokens_out
    raw: dict[str, Any] | None = None

    @property
    def cold(self) -> bool:
        return self.load_ms is not None and self.load_ms > 250.0


# --------------------------------------------------------------------------- execution


@dataclass(slots=True)
class NodeResult:
    node_id: str
    node_type: str
    output: Any = None
    status: NodeStatus = NodeStatus.OK
    ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    shadow_cost_usd: float = 0.0
    provider: str | None = None
    model: str | None = None
    cold_start: bool = False
    error: str | None = None
    signals: dict[str, float] = field(default_factory=dict)
    started_at: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in (NodeStatus.OK, NodeStatus.CACHED)

    @property
    def effective_cost_usd(self) -> float:
        """Real spend plus disclosed shadow cost for local compute."""
        return self.cost_usd + self.shadow_cost_usd


@dataclass(slots=True)
class ExecutionPlan:
    template_id: str
    nodes: dict[str, NodeSpec]
    edges: list[tuple[str, str]] = field(default_factory=list)
    why: list[str] = field(default_factory=list)
    predicted_quality: float | None = None
    predicted_cost_usd: float | None = None
    predicted_latency_ms: float | None = None


@dataclass(slots=True)
class StageRecord:
    stage_no: int
    template_id: str
    signals: dict[str, float] = field(default_factory=dict)
    p_correct: float | None = None
    tau: float | None = None
    decision: Literal["accept", "repair", "stop", "abstain"] | None = None
    diagnosis: str | None = None
    repair: str | None = None
    expected_gain: float | None = None
    actual_gain: float | None = None


@dataclass(slots=True)
class Trace:
    trace_id: str
    request: Request
    need: NeedVector | None = None
    plans: list[ExecutionPlan] = field(default_factory=list)
    node_results: list[NodeResult] = field(default_factory=list)
    stages: list[StageRecord] = field(default_factory=list)
    answer: str | None = None
    termination_reason: str | None = None
    below_guarantee: bool = False
    abstained: bool = False

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.node_results)

    @property
    def total_shadow_cost_usd(self) -> float:
        return sum(r.shadow_cost_usd for r in self.node_results)

    @property
    def total_ms(self) -> float:
        if not self.node_results:
            return 0.0
        start = min(r.started_at for r in self.node_results)
        end = max(r.started_at + r.ms / 1000.0 for r in self.node_results)
        return (end - start) * 1000.0
