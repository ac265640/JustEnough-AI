"""Async trace store.

``TraceStore`` owns the engine and exposes the few writes the hot path needs.
SQLite runs in WAL mode so the dashboard can read while requests write.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import event, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from justenough.core.config import REPO_ROOT
from justenough.core.types import NodeResult, Request, Trace
from justenough.storage.models import (
    SCHEMA_VERSION,
    Base,
    MetaRow,
    NodeRunRow,
    RequestRow,
    ResponseRow,
    StageRow,
)


def _sqlite_pragmas(dbapi_conn: Any, _: Any) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()


def _normalise_url(url: str) -> str:
    """Make relative SQLite paths relative to the repo root and ensure the dir exists."""
    u = make_url(url)
    if u.drivername.startswith("sqlite") and u.database and u.database != ":memory:":
        path = Path(u.database)
        if not path.is_absolute():
            path = REPO_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        u = u.set(database=str(path))
    return u.render_as_string(hide_password=False)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TraceStore:
    def __init__(self, url: str) -> None:
        self.url = _normalise_url(url)
        self.engine: AsyncEngine = create_async_engine(self.url, future=True)
        if self.engine.dialect.name == "sqlite":
            event.listen(self.engine.sync_engine, "connect", _sqlite_pragmas)
        self.session = async_sessionmaker(self.engine, expire_on_commit=False)

    async def init(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with self.session() as s, s.begin():
            await s.merge(MetaRow(key="schema_version", value=str(SCHEMA_VERSION)))

    async def close(self) -> None:
        await self.engine.dispose()

    # ------------------------------------------------------------------ writes

    async def write_request(self, req: Request, policy: dict[str, Any], need: dict[str, Any] | None = None) -> None:
        async with self.session() as s, s.begin():
            await s.merge(
                RequestRow(
                    trace_id=req.trace_id,
                    ts=req.received_at,
                    caller_id=req.caller_id,
                    preset=req.preset,
                    policy_json=policy,
                    modality=req.modality.value,
                    text_hash=text_hash(req.text),
                    need_vector_json=need,
                )
            )

    async def write_node_runs(self, trace_id: str, results: Sequence[NodeResult]) -> None:
        if not results:
            return
        async with self.session() as s, s.begin():
            s.add_all(
                NodeRunRow(
                    trace_id=trace_id,
                    node_id=r.node_id,
                    node_type=r.node_type,
                    provider=r.provider,
                    model=r.model,
                    start_ts=r.started_at,
                    ms=r.ms,
                    tokens_in=r.tokens_in,
                    tokens_out=r.tokens_out,
                    cost_usd=r.cost_usd,
                    shadow_cost_usd=r.shadow_cost_usd,
                    cold_start=r.cold_start,
                    status=r.status.value,
                    error=r.error,
                )
                for r in results
            )

    async def write_trace(self, trace: Trace) -> None:
        """Persist stages and the final response of a finished trace."""
        async with self.session() as s, s.begin():
            for st in trace.stages:
                s.add(
                    StageRow(
                        trace_id=trace.trace_id,
                        stage_no=st.stage_no,
                        template_id=st.template_id,
                        signals_json=st.signals,
                        p_correct=st.p_correct,
                        tau=st.tau,
                        decision=st.decision,
                        diagnosis=st.diagnosis,
                        repair=st.repair,
                        expected_gain=st.expected_gain,
                        actual_gain=st.actual_gain,
                    )
                )
            await s.merge(
                ResponseRow(
                    trace_id=trace.trace_id,
                    answer=trace.answer,
                    termination_reason=trace.termination_reason,
                    total_ms=trace.total_ms,
                    total_cost_usd=trace.total_cost_usd,
                    total_shadow_cost_usd=trace.total_shadow_cost_usd,
                    below_guarantee=trace.below_guarantee,
                    abstained=trace.abstained,
                )
            )

    # ------------------------------------------------------------------ reads

    async def node_runs(self, trace_id: str) -> list[NodeRunRow]:
        async with self.session() as s:
            res = await s.execute(select(NodeRunRow).where(NodeRunRow.trace_id == trace_id).order_by(NodeRunRow.id))
            return list(res.scalars())
