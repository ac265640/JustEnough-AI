"""Inference Policy: the per-request contract a caller attaches.

A policy carries hard constraints (cost cap, latency cap, privacy level) that
the planner may never violate, a reliability target (``alpha``: the maximum
tolerated error rate among accepted answers), whether abstaining is allowed,
and the soft trade-off weights the optimiser uses inside the feasible set.

Policies are resolved in three layers, later layers winning:
preset defaults -> HTTP headers -> request body overrides.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from justenough.core.types import PrivacyLevel


class InferencePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "balanced"
    alpha: float = Field(0.08, gt=0.0, lt=0.5, description="Max error among accepted answers")
    max_cost_usd: float = Field(0.01, ge=0.0, description="Hard per-request spend cap")
    max_latency_ms: float = Field(8_000, gt=0, description="Hard p95 latency cap")
    privacy: PrivacyLevel = PrivacyLevel.PUBLIC
    allow_abstain: bool = False
    lambda_cost: float = Field(50.0, ge=0.0, description="Utility penalty per USD")
    lambda_latency: float = Field(0.05, ge=0.0, description="Utility penalty per second")
    value_scale: float = Field(1.0, gt=0.0, description="Scales V(risk), the value of a right answer")
    allow_direct_stream: bool = False  # reserved: streaming is always gate-before-token today (docs/qa_bank.md #36)

    @field_validator("privacy", mode="before")
    @classmethod
    def _coerce_privacy(cls, v: Any) -> Any:
        return v.lower().replace("-", "_") if isinstance(v, str) else v

    @property
    def allow_cloud(self) -> bool:
        return self.privacy.allows_cloud

    def merged(self, overrides: Mapping[str, Any]) -> InferencePolicy:
        """Return a new policy with the given fields replaced (validated)."""
        clean = {k: v for k, v in overrides.items() if v is not None}
        if not clean:
            return self
        return InferencePolicy.model_validate({**self.model_dump(), **clean})


# Header name -> policy field. Header values arrive as strings and are
# coerced by pydantic during ``merged``.
POLICY_HEADERS: dict[str, str] = {
    "x-je-alpha": "alpha",
    "x-je-max-cost-usd": "max_cost_usd",
    "x-je-max-latency-ms": "max_latency_ms",
    "x-je-privacy": "privacy",
    "x-je-allow-abstain": "allow_abstain",
}


class PolicyRegistry:
    """Holds named presets and resolves a request's effective policy."""

    def __init__(self, presets: Mapping[str, InferencePolicy], default: str = "balanced") -> None:
        if default not in presets:
            raise ValueError(f"default preset {default!r} not in presets {sorted(presets)}")
        self._presets = dict(presets)
        self.default = default

    @classmethod
    def from_config(cls, raw: Mapping[str, Mapping[str, Any]], default: str = "balanced") -> PolicyRegistry:
        return cls({name: InferencePolicy(name=name, **vals) for name, vals in raw.items()}, default)

    def names(self) -> list[str]:
        return sorted(self._presets)

    def get(self, name: str | None) -> InferencePolicy:
        key = name or self.default
        try:
            return self._presets[key]
        except KeyError as exc:
            raise KeyError(f"unknown policy preset {key!r}; known: {self.names()}") from exc

    def put(self, policy: InferencePolicy) -> None:
        self._presets[policy.name] = policy

    def resolve(
        self,
        preset: str | None = None,
        headers: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> InferencePolicy:
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        preset = headers.get("x-je-policy", preset)
        policy = self.get(preset)
        from_headers = {field: headers[h] for h, field in POLICY_HEADERS.items() if h in headers}
        policy = policy.merged(from_headers)
        if body:
            policy = policy.merged({k: v for k, v in body.items() if k != "preset"})
        return policy
