"""The meter: every node call becomes one metered ``NodeResult``.

Usage::

    async with meter.node(trace, "gen", "llm", provider="ollama", model="qwen3:1.7b", local=True) as m:
        res = await router.call("S", msgs)
        m.record_gen(res)

On exit the meter stamps wall-clock latency, prices the call (real cost for
cloud models, disclosed shadow cost for local ones), captures exceptions as
typed statuses without swallowing them, appends the result to the trace and
emits ``node_started`` / ``node_finished`` events. Benchmarks use exactly the
same path, so product numbers and benchmark numbers cannot drift apart.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from justenough.core.errors import ProviderTimeout
from justenough.core.events import EventBus
from justenough.core.logging import get_logger
from justenough.core.pricing import PricingTable
from justenough.core.types import GenResult, NodeResult, NodeStatus, Trace

log = get_logger(__name__)


class NodeMeter:
    """Handle yielded inside ``Meter.node``; fills in the result."""

    __slots__ = ("_gen", "local", "result")

    def __init__(self, result: NodeResult, local: bool) -> None:
        self.result = result
        self.local = local
        self._gen: GenResult | None = None

    def record_gen(self, gen: GenResult, output: Any = None) -> None:
        self._gen = gen
        r = self.result
        r.output = gen.text if output is None else output
        r.tokens_in = gen.tokens_in
        r.tokens_out = gen.tokens_out
        r.provider = gen.provider
        r.model = gen.model
        r.cold_start = gen.cold

    def record(self, output: Any, **signals: float) -> None:
        self.result.output = output
        self.result.signals.update(signals)

    def signal(self, name: str, value: float) -> None:
        self.result.signals[name] = float(value)


class Meter:
    def __init__(self, pricing: PricingTable, bus: EventBus | None = None) -> None:
        self.pricing = pricing
        self.bus = bus

    def _price(self, m: NodeMeter) -> None:
        r = m.result
        if m._gen is None:
            # Non-LLM node: local CPU work is shadow-priced only when it is slow
            # enough to matter; deterministic tools stay effectively free.
            return
        if m.local:
            r.shadow_cost_usd = self.pricing.shadow_cost(r.ms)
            return
        if r.provider and r.model and self.pricing.has(r.provider, r.model):
            r.cost_usd = self.pricing.cloud_cost(r.provider, r.model, r.tokens_in, r.tokens_out)
        else:
            log.warning("unpriced_model", provider=r.provider, model=r.model)

    @asynccontextmanager
    async def node(
        self,
        trace: Trace | None,
        node_id: str,
        node_type: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        local: bool = True,
    ) -> AsyncIterator[NodeMeter]:
        trace_id = trace.trace_id if trace else "-"
        result = NodeResult(node_id=node_id, node_type=node_type, provider=provider, model=model)
        m = NodeMeter(result, local)
        result.started_at = time.time()
        t0 = time.perf_counter()
        if self.bus:
            self.bus.emit("node_started", trace_id, node_id=node_id, node_type=node_type, model=model)
        try:
            yield m
        except ProviderTimeout as exc:
            result.status, result.error = NodeStatus.TIMEOUT, str(exc)
            raise
        except Exception as exc:
            result.status, result.error = NodeStatus.ERROR, f"{type(exc).__name__}: {exc}"
            raise
        except asyncio.CancelledError:
            result.status, result.error = NodeStatus.CANCELLED, "cancelled (deadline or sibling failure)"
            raise
        finally:
            result.ms = (time.perf_counter() - t0) * 1000.0
            if m._gen is not None and m._gen.raw and m._gen.raw.get("cached"):
                # Replayed from the benchmark response cache: report the original call's latency.
                result.ms = m._gen.latency_ms
            self._price(m)
            if trace is not None:
                trace.node_results.append(result)
            if self.bus:
                self.bus.emit(
                    "node_finished",
                    trace_id,
                    node_id=node_id,
                    node_type=node_type,
                    status=result.status.value,
                    ms=round(result.ms, 1),
                    cost_usd=result.cost_usd,
                    shadow_cost_usd=result.shadow_cost_usd,
                )
            log.debug(
                "node_finished",
                trace_id=trace_id,
                node_id=node_id,
                status=result.status.value,
                ms=round(result.ms, 1),
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                cost_usd=result.cost_usd,
            )
