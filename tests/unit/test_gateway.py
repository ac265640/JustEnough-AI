"""Gateway: OpenAI wire format, policy headers, passthrough, gate-before-token streaming, auth."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from justenough.core.events import EventBus
from justenough.core.policy import InferencePolicy, PolicyRegistry
from justenough.gateway.app import RateLimiter, create_app


class FakeEngine:
    cold = False

    def __init__(self) -> None:
        self.rt = SimpleNamespace(
            policies=PolicyRegistry({"balanced": InferencePolicy(name="balanced"),
                                     "strict": InferencePolicy(name="strict", alpha=0.03, allow_abstain=True)}),
            bus=EventBus(), router=SimpleNamespace(circuit_states=lambda: {}))
        self.calls: list[tuple[str, Any]] = []
        self.traces: dict[str, Any] = {}

    async def complete(self, req: Any, policy: InferencePolicy, kb: Any = None) -> dict[str, Any]:
        self.calls.append(("auto", req, policy))
        self.rt.bus.emit("node_started", req.trace_id, node_id="gen")
        return {"answer": "Paris.", "x_justenough": {"trace_id": req.trace_id, "route": "T2", "accepted": True,
                                                     "cost_usd": 0.0, "shadow_cost_usd": 0.0}}

    async def passthrough(self, req: Any, policy: InferencePolicy, template: str, kb: Any = None) -> dict[str, Any]:
        self.calls.append((template, req, policy))
        return {"answer": "fixed", "x_justenough": {"trace_id": req.trace_id, "route": template, "cost_usd": 0.0}}

    def feedback(self, trace_id: str, correct: bool) -> bool:
        return trace_id == "known"

    def recent(self, n: int) -> list[dict[str, Any]]:
        return []

    def what_if(self, trace_id: str, policy: InferencePolicy) -> dict[str, Any] | None:
        return {"policy": policy.name} if trace_id == "known" else None

    def status(self) -> dict[str, Any]:
        return {"ok": True}

    learner = SimpleNamespace(status=lambda: {})


@pytest.fixture
def client_engine() -> tuple[TestClient, FakeEngine]:
    e = FakeEngine()
    return TestClient(create_app(e)), e  # type: ignore[arg-type]


def test_chat_completion_shape_and_policy_headers(client_engine: tuple[TestClient, FakeEngine]) -> None:
    c, e = client_engine
    with c:
        r = c.post("/v1/chat/completions", headers={"X-JE-Policy": "strict", "X-JE-Alpha": "0.05", "X-JE-Domain": "customer_support"},
                   json={"model": "justenough", "messages": [{"role": "system", "content": "be brief"},
                                                             {"role": "user", "content": "Capital of France?"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion" and body["choices"][0]["message"]["content"] == "Paris."
    assert body["x_justenough"]["route"] == "T2"
    _, req, pol = e.calls[0]
    assert pol.name == "strict" and pol.alpha == 0.05 and pol.allow_abstain
    assert req.preset == "customer_support" and req.system == "be brief"


def test_passthrough_images_and_errors(client_engine: tuple[TestClient, FakeEngine]) -> None:
    c, e = client_engine
    img = "data:image/png;base64," + base64.b64encode(b"png").decode()
    with c:
        r = c.post("/v1/chat/completions", json={"model": "justenough/T3", "messages": [
            {"role": "user", "content": [{"type": "text", "text": "total?"}, {"type": "image_url", "image_url": {"url": img}}]}]})
        assert r.status_code == 200 and e.calls[-1][0] == "T3" and e.calls[-1][1].images[0].data == b"png"
        assert c.post("/v1/chat/completions", json={"model": "justenough/T99", "messages": [{"role": "user", "content": "x"}]}).status_code == 404
        assert c.post("/v1/chat/completions", json={"messages": []}).status_code == 400
        assert c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}],
                                                    "x_justenough": {"alpha": 7}}).status_code == 400


def test_streaming_releases_text_after_gate(client_engine: tuple[TestClient, FakeEngine]) -> None:
    c, _ = client_engine
    with c, c.stream("POST", "/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "q"}]}) as r:
        lines = [ln for ln in r.iter_lines() if ln]
    data = [json.loads(ln[6:]) for ln in lines if ln.startswith("data: {")]
    assert lines[-1] == "data: [DONE]"
    assert "".join(d["choices"][0]["delta"].get("content", "") for d in data) == "Paris."
    assert data[-1]["x_justenough"]["accepted"] is True


def test_product_endpoints(client_engine: tuple[TestClient, FakeEngine]) -> None:
    c, _ = client_engine
    with c:
        assert c.post("/v1/feedback", json={"trace_id": "known", "correct": True}).json()["ok"]
        assert c.post("/v1/feedback", json={"trace_id": "nope", "correct": True}).status_code == 404
        assert c.post("/v1/replay", json={"trace_id": "known", "preset": "strict"}).json()["policy"] == "strict"
        assert len(c.get("/v1/models").json()["data"]) > 5
        assert c.get("/healthz").json()["status"] == "ok" and c.get("/readyz").status_code == 200
        assert b"je_requests_total" in c.get("/metrics").content


def test_api_keys_and_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JE_API_KEYS", "secret-1")
    c = TestClient(create_app(FakeEngine()))  # type: ignore[arg-type]
    msg = {"messages": [{"role": "user", "content": "q"}]}
    with c:
        assert c.post("/v1/chat/completions", json=msg).status_code == 401
        assert c.post("/v1/chat/completions", json=msg, headers={"Authorization": "Bearer secret-1"}).status_code == 200
    rl = RateLimiter(2)
    assert rl.allow("k") and rl.allow("k") and not rl.allow("k")
