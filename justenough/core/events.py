"""Minimal in-process async pub/sub.

Subscribers listen to one trace id or to ``"*"`` for everything. Queues are
bounded; a slow subscriber drops its oldest events instead of stalling the
request path. The gateway bridges this bus to SSE in a later phase.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

WILDCARD = "*"


@dataclass(slots=True)
class Event:
    type: str
    trace_id: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {"type": self.type, "trace_id": self.trace_id, "ts": self.ts, **self.data}


class EventBus:
    def __init__(self, maxsize: int = 1000) -> None:
        self._subs: dict[str, set[asyncio.Queue[Event]]] = defaultdict(set)
        self._maxsize = maxsize

    def publish(self, event: Event) -> None:
        for key in (event.trace_id, WILDCARD):
            for q in tuple(self._subs.get(key, ())):
                if q.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                q.put_nowait(event)

    def emit(self, type_: str, trace_id: str, **data: Any) -> None:
        self.publish(Event(type_, trace_id, data))

    @contextlib.asynccontextmanager
    async def subscribe(self, key: str = WILDCARD) -> AsyncIterator[asyncio.Queue[Event]]:
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._maxsize)
        self._subs[key].add(q)
        try:
            yield q
        finally:
            self._subs[key].discard(q)
            if not self._subs[key]:
                del self._subs[key]

    def subscriber_count(self, key: str = WILDCARD) -> int:
        return len(self._subs.get(key, ()))


_BUS: EventBus | None = None


def get_bus() -> EventBus:
    global _BUS
    if _BUS is None:
        _BUS = EventBus()
    return _BUS
