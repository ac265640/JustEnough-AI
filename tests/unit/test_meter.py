from __future__ import annotations

import pytest

from justenough.core.errors import ProviderTimeout
from justenough.core.events import EventBus
from justenough.core.pricing import PricingTable
from justenough.core.types import GenResult, NodeStatus, Request, Trace
from justenough.executor.meter import Meter


def _trace() -> Trace:
    r = Request(text="q")
    return Trace(trace_id=r.trace_id, request=r)


async def test_cloud_call_is_priced(pricing: PricingTable) -> None:
    meter, trace = Meter(pricing), _trace()
    async with meter.node(trace, "gen", "llm", local=False) as m:
        m.record_gen(GenResult("hi", model="big", provider="cloud", tokens_in=1000, tokens_out=500))
    r = trace.node_results[0]
    assert r.status is NodeStatus.OK
    assert r.cost_usd == pytest.approx(0.003)
    assert r.shadow_cost_usd == 0.0
    assert r.ms > 0


async def test_local_call_gets_shadow_cost_only(pricing: PricingTable) -> None:
    meter, trace = Meter(pricing), _trace()
    async with meter.node(trace, "gen", "llm", local=True) as m:
        m.record_gen(GenResult("hi", model="small", provider="ollama", tokens_in=10, tokens_out=5, load_ms=900))
    r = trace.node_results[0]
    assert r.cost_usd == 0.0
    assert r.shadow_cost_usd == pytest.approx(r.ms / 1000 * 0.001)
    assert r.cold_start


async def test_failure_recorded_and_reraised(pricing: PricingTable) -> None:
    bus = EventBus()
    meter, trace = Meter(pricing, bus), _trace()
    async with bus.subscribe(trace.trace_id) as q:
        with pytest.raises(ProviderTimeout):
            async with meter.node(trace, "gen", "llm"):
                raise ProviderTimeout("ollama", 1.0)
        types = [q.get_nowait().type for _ in range(q.qsize())]
    r = trace.node_results[0]
    assert r.status is NodeStatus.TIMEOUT
    assert "timed out" in (r.error or "")
    assert types == ["node_started", "node_finished"]


async def test_generic_error_status(pricing: PricingTable) -> None:
    meter, trace = Meter(pricing), _trace()
    with pytest.raises(RuntimeError):
        async with meter.node(trace, "x", "tool"):
            raise RuntimeError("boom")
    assert trace.node_results[0].status is NodeStatus.ERROR


async def test_unpriced_cloud_model_does_not_crash(pricing: PricingTable) -> None:
    meter, trace = Meter(pricing), _trace()
    async with meter.node(trace, "gen", "llm", local=False) as m:
        m.record_gen(GenResult("hi", model="unknown", provider="cloud", tokens_in=1, tokens_out=1))
    assert trace.node_results[0].cost_usd == 0.0
