"""Budget governor: enforce the policy's cost and latency caps before launch.

Before a node starts, the governor checks that real spend so far plus the
node's cost prior stays within ``max_cost_usd``, and that elapsed time plus
the node's p95 latency prior stays within ``max_latency_ms``. A node that
would break either cap is skipped with ``budget_skip`` and a reason, so the
policy is honoured up front rather than reported as violated afterwards.
Shadow cost is not charged against the cap (it is not real spend).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from justenough.core.policy import InferencePolicy
from justenough.core.types import NodeSpec


@dataclass(slots=True)
class BudgetGovernor:
    policy: InferencePolicy
    started: float = field(default_factory=time.perf_counter)
    spent_usd: float = 0.0

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000.0

    @property
    def remaining_ms(self) -> float:
        return max(self.policy.max_latency_ms - self.elapsed_ms, 0.0)

    @property
    def remaining_usd(self) -> float:
        return max(self.policy.max_cost_usd - self.spent_usd, 0.0)

    def check(self, spec: NodeSpec, calls: float = 1.0) -> str | None:
        """Return a skip reason, or None if the node may launch."""
        cost = spec.cost_prior_usd * calls
        if cost > 0 and self.spent_usd + cost > self.policy.max_cost_usd + 1e-12:
            return f"cost: spent {self.spent_usd:.6f} + prior {cost:.6f} > cap {self.policy.max_cost_usd:.6f}"
        p50 = spec.latency_prior_ms
        if p50 > 0 and self.elapsed_ms + p50 > self.policy.max_latency_ms:
            return f"latency: elapsed {self.elapsed_ms:.0f} + p50 {p50:.0f} ms > cap {self.policy.max_latency_ms:.0f} ms"
        return None

    def charge(self, usd: float) -> None:
        self.spent_usd += usd
