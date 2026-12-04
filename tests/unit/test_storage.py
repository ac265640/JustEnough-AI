from __future__ import annotations

from justenough.core.types import NodeResult, NodeStatus, Request, StageRecord, Trace
from justenough.storage.db import TraceStore


async def test_round_trip(db_url: str) -> None:
    store = TraceStore(db_url)
    await store.init()
    req = Request(text="hello")
    trace = Trace(trace_id=req.trace_id, request=req, answer="hi", termination_reason="accept")
    trace.node_results.append(
        NodeResult("gen", "llm", status=NodeStatus.OK, ms=12.5, cost_usd=0.001, started_at=1.0, model="m")
    )
    trace.stages.append(StageRecord(1, "T2", p_correct=0.9, tau=0.8, decision="accept"))
    await store.write_request(req, {"name": "balanced"})
    await store.write_node_runs(trace.trace_id, trace.node_results)
    await store.write_trace(trace)
    rows = await store.node_runs(trace.trace_id)
    assert len(rows) == 1 and rows[0].ms == 12.5 and rows[0].status == "ok"
    await store.close()


async def test_wal_mode_enabled(db_url: str) -> None:
    store = TraceStore(db_url)
    await store.init()
    async with store.engine.connect() as conn:
        mode = (await conn.exec_driver_sql("PRAGMA journal_mode")).scalar()
    assert mode == "wal"
    await store.close()
