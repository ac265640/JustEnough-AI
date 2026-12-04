from __future__ import annotations

from justenough.core.events import EventBus


async def test_trace_and_wildcard_subscribers() -> None:
    bus = EventBus()
    async with bus.subscribe("tr_1") as q1, bus.subscribe() as qall:
        bus.emit("node_started", "tr_1", node_id="a")
        bus.emit("node_started", "tr_2", node_id="b")
        assert q1.qsize() == 1
        assert qall.qsize() == 2
        ev = q1.get_nowait()
        assert ev.as_dict()["node_id"] == "a"
    assert bus.subscriber_count() == 0


async def test_slow_subscriber_drops_oldest() -> None:
    bus = EventBus(maxsize=2)
    async with bus.subscribe() as q:
        for i in range(5):
            bus.emit("e", "t", i=i)
        assert [q.get_nowait().data["i"] for _ in range(2)] == [3, 4]
