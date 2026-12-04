"""Per-provider circuit breakers and fault injection.

Breaker: a rolling window of the last 20 calls. It opens when at least half
of a window of 6 or more calls failed, or after 3 consecutive timeouts.
While open, calls fail fast with ``ProviderUnavailable`` so failover starts
immediately instead of waiting on a dead provider. After 30 s one half-open
probe is allowed; success closes the circuit, failure re-opens it.

Fault injection wraps a provider so it fails, times out or slows down on
demand. Tests and the demo's "outage" preset use it; it is never active
unless explicitly enabled.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from justenough.core.errors import ProviderError, ProviderTimeout, ProviderUnavailable
from justenough.core.events import EventBus
from justenough.core.types import GenResult, Msg


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    provider: str
    window: int = 20
    min_calls: int = 6
    failure_ratio: float = 0.5
    consecutive_timeouts: int = 3
    cooldown_s: float = 30.0
    state: CircuitState = CircuitState.CLOSED
    _results: deque[bool] = field(default_factory=lambda: deque(maxlen=20))
    _timeouts: int = 0
    _opened_at: float = 0.0
    _probe_inflight: bool = False
    bus: EventBus | None = None

    def allow(self) -> bool:
        if self.state is CircuitState.CLOSED:
            return True
        if self.state is CircuitState.OPEN and time.monotonic() - self._opened_at >= self.cooldown_s:
            self._set(CircuitState.HALF_OPEN)
        if self.state is CircuitState.HALF_OPEN and not self._probe_inflight:
            self._probe_inflight = True
            return True
        return False

    def record(self, ok: bool, timeout: bool = False) -> None:
        self._results.append(ok)
        self._timeouts = 0 if ok else self._timeouts + (1 if timeout else 0)
        if self.state is CircuitState.HALF_OPEN:
            self._probe_inflight = False
            self._set(CircuitState.CLOSED if ok else CircuitState.OPEN)
            if ok:
                self._results.clear()
            return
        fails = self._results.count(False)
        if self._timeouts >= self.consecutive_timeouts or (
            len(self._results) >= self.min_calls and fails / len(self._results) >= self.failure_ratio
        ):
            self._set(CircuitState.OPEN)

    def _set(self, state: CircuitState) -> None:
        if state is self.state:
            return
        self.state = state
        if state is CircuitState.OPEN:
            self._opened_at = time.monotonic()
        if self.bus:
            self.bus.emit("circuit_state", "-", provider=self.provider, state=state.value)

    def snapshot(self) -> dict[str, Any]:
        return {"provider": self.provider, "state": self.state.value, "recent_failures": self._results.count(False),
                "recent_calls": len(self._results)}


class GuardedProvider:
    """Wraps a provider with its circuit breaker (and optional fault injection)."""

    def __init__(self, inner: Any, breaker: CircuitBreaker) -> None:
        self.inner, self.breaker = inner, breaker
        self.name, self.local = inner.name, inner.local
        self.supports_logprobs = inner.supports_logprobs
        self.fault: Fault | None = None

    async def generate(self, messages: list[Msg], **kw: Any) -> GenResult:
        if not self.breaker.allow():
            raise ProviderUnavailable(self.name, "circuit open")
        try:
            if self.fault is not None:
                await self.fault.apply(self.name)
            res: GenResult = await self.inner.generate(messages, **kw)
        except ProviderTimeout:
            self.breaker.record(False, timeout=True)
            raise
        except ProviderError as exc:
            # A 429 is a per-model quota or rate limit, not a provider outage:
            # it must not open the breaker for the provider's other models.
            if exc.status != 429:
                self.breaker.record(False)
            raise
        except asyncio.CancelledError:
            raise
        self.breaker.record(True)
        return res

    async def health(self) -> bool:
        return self.breaker.state is not CircuitState.OPEN and bool(await self.inner.health())

    async def aclose(self) -> None:
        await self.inner.aclose()


@dataclass(slots=True)
class Fault:
    mode: str  # "fail" | "timeout" | "slow"
    rate: float = 1.0
    delay_s: float = 2.0

    async def apply(self, provider: str) -> None:
        if random.random() >= self.rate:
            return
        if self.mode == "fail":
            raise ProviderError(provider, "injected fault: provider outage", transient=False, status=503)
        if self.mode == "timeout":
            raise ProviderTimeout(provider, 0.0)
        if self.mode == "slow":
            await asyncio.sleep(self.delay_s)
