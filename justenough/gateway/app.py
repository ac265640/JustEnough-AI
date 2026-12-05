"""OpenAI-compatible gateway.

Drop-in: point any OpenAI client at ``http://host:8000/v1`` and change
nothing else. The Inference Policy rides along as headers (``X-JE-Policy`` preset, then
``X-JE-Alpha``, ``X-JE-Max-Cost-Usd``, ``X-JE-Max-Latency-Ms``,
``X-JE-Privacy``, ``X-JE-Allow-Abstain`` overrides) or as an
``x_justenough`` body field (``{"policy": "strict", "alpha": 0.05, ...}``).
``X-JE-Domain`` (or ``x_justenough.domain``) selects the knowledge base,
e.g. ``customer_support``. Every response carries the full ``x_justenough``
trace.

Models
* ``justenough`` / ``justenough/auto``: the adaptive engine.
* ``justenough/T3`` (any template id): passthrough to one fixed graph with
  no controller. This is how the baselines are served through the same
  gateway in the benchmark.

Streaming is **gate-before-token**: progress (``je.node`` events) streams as
SSE comments, which OpenAI clients ignore, and answer text is released only
after the reliability gate has decided, so a client never shows text that
is later retracted.

Other endpoints: ``/v1/models``, ``/v1/feedback``, ``/v1/traces``,
``/v1/traces/{id}``, ``/v1/replay``, ``/v1/events`` (SSE bus for Mission
Control), ``/v1/status``, ``/metrics`` (Prometheus), ``/healthz``,
``/readyz``. API keys (``JE_API_KEYS``, comma-separated) and a per-key token
bucket (``JE_RATE_PER_MIN``) apply when configured.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from justenough.core.errors import PolicyViolation
from justenough.core.logging import configure_logging, get_logger
from justenough.core.policy import InferencePolicy
from justenough.core.types import ImagePart, Msg
from justenough.core.types import Request as JERequest
from justenough.engine import Engine
from justenough.planner.templates import TEMPLATES

log = get_logger(__name__)

REQS = Counter("je_requests_total", "Requests served", ["mode", "route", "accepted"])
COST = Counter("je_cost_usd_total", "Real spend in USD")
SHADOW = Counter("je_shadow_cost_usd_total", "Disclosed local shadow cost in USD")
TRACE_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
LAT = Histogram("je_request_latency_seconds", "End-to-end latency", buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64))


# ----------------------------------------------------------------------------- wire models
class FeedbackIn(BaseModel):
    trace_id: str
    correct: bool


class ReplayIn(BaseModel):
    trace_id: str
    preset: str | None = None
    policy: dict[str, Any] = {}


def _parse_messages(messages: list[dict[str, Any]]) -> tuple[str, list[ImagePart], list[Msg], str | None]:
    """Last user message -> question (+ images); earlier turns -> history; system prompt kept."""
    system, history, text, images = None, [], "", []
    for i, m in enumerate(messages):
        role, content = m.get("role"), m.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        texts, imgs = [], []
        for p in parts:
            if p.get("type") == "text":
                texts.append(p.get("text", ""))
            elif p.get("type") == "image_url":
                url = (p.get("image_url") or {}).get("url", "")
                if url.startswith("data:") and ";base64," in url:
                    mime, b64 = url[5:].split(";base64,", 1)
                    imgs.append(ImagePart(base64.b64decode(b64), mime))
                else:
                    raise HTTPException(400, "image_url must be a base64 data URL")
        joined = "\n".join(texts)
        if role == "system":
            system = joined
        elif role == "user" and i == len(messages) - 1:
            text, images = joined, imgs
        elif role in ("user", "assistant"):
            history.append(Msg(role, joined))
    if not text and not images:
        raise HTTPException(400, "the last message must be a user message with content")
    return text, images, history, system


def _completion(model: str, answer: str, x: dict[str, Any], usage: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{x.get('trace_id', uuid.uuid4().hex)}", "object": "chat.completion", "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "x_justenough": x,
    }


# ----------------------------------------------------------------------------- auth & rate limit
class RateLimiter:
    def __init__(self, per_min: float) -> None:
        self.rate, self.buckets = per_min / 60.0, {}  # type: dict[str, tuple[float, float]]
        self.cap = max(per_min, 1.0)

    def allow(self, key: str) -> bool:
        if self.rate <= 0:
            return True
        now = time.monotonic()
        tokens, last = self.buckets.get(key, (self.cap, now))
        tokens = min(self.cap, tokens + (now - last) * self.rate)
        if tokens < 1.0:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1.0, now)
        return True


def create_app(engine: Engine | None = None) -> FastAPI:
    keys = {k.strip() for k in os.environ.get("JE_API_KEYS", "").split(",") if k.strip()}
    limiter = RateLimiter(float(os.environ.get("JE_RATE_PER_MIN", "0")))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.environ.get("JE_LOG_LEVEL", "INFO"))
        if engine is None:
            app.state.engine = await Engine.create()
        yield
        if engine is None:
            await app.state.engine.close()

    app = FastAPI(title="JustEnough AI", version="0.10.0", lifespan=lifespan)
    if engine is not None:  # injected (tests, benchmark): usable even without a lifespan run
        app.state.engine = engine
    app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("JE_CORS", "*").split(","), allow_methods=["*"],
                       allow_headers=["*"])

    def caller(request: Request) -> str:
        auth = request.headers.get("authorization", "")
        key = auth.removeprefix("Bearer ").strip()
        if keys and key not in keys:
            raise HTTPException(401, "invalid or missing API key")
        who = key[-6:] if key else (request.client.host if request.client else "anon")
        if not limiter.allow(who):
            raise HTTPException(429, "rate limit exceeded")
        return who

    def eng(request: Request) -> Engine:
        e: Engine = request.app.state.engine
        return e

    def resolve_policy(e: Engine, request: Request, body: dict[str, Any]) -> tuple[InferencePolicy, str | None]:
        """Policy preset from ``X-JE-Policy`` / ``x_justenough.policy``; field overrides from headers and body.

        The knowledge domain (``X-JE-Domain`` / ``x_justenough.domain``) is separate: it selects the
        knowledge base, not the contract.
        """
        xj = dict(body.get("x_justenough") or {})
        preset = xj.pop("policy", None)
        domain = request.headers.get("x-je-domain") or xj.pop("domain", None)
        xj.pop("preset", None)
        try:
            pol = e.rt.policies.resolve(preset, dict(request.headers), xj)
        except Exception as exc:
            raise HTTPException(400, f"invalid inference policy: {exc}") from exc
        return pol, domain

    # ------------------------------------------------------------------ OpenAI surface
    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        ids = ["justenough", "justenough/auto", *(f"justenough/{t}" for t in TEMPLATES if t != "T0")]
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "justenough"} for i in ids]}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(request: Request, who: str = Depends(caller), e: Engine = Depends(eng)) -> Any:
        body = await request.json()
        model = str(body.get("model") or "justenough")
        text, images, history, system = _parse_messages(body.get("messages") or [])
        policy, domain = resolve_policy(e, request, body)
        req = JERequest(text=text, images=images, history=history, system=system, caller_id=who, preset=domain or "general")
        if (rid := request.headers.get("x-request-id", "")) and TRACE_ID.fullmatch(rid) and e.traces.get(rid) is None:
            req.trace_id = rid  # a client-chosen id lets a dashboard follow /v1/events for its own request
        template = model.split("/", 1)[1] if "/" in model else "auto"
        if template != "auto" and template not in TEMPLATES:
            raise HTTPException(404, f"unknown model {model!r}")

        async def run() -> dict[str, Any]:
            t0 = time.perf_counter()
            try:
                out = await (e.passthrough(req, policy, template) if template != "auto" else e.complete(req, policy))
            except PolicyViolation as exc:
                raise HTTPException(422, f"request violates the inference policy: {exc}") from exc
            x = out["x_justenough"]
            REQS.labels("passthrough" if template != "auto" else "auto", x.get("route", "?"), str(x.get("accepted", True))).inc()
            COST.inc(x.get("cost_usd", 0.0))
            SHADOW.inc(x.get("shadow_cost_usd", 0.0))
            LAT.observe(time.perf_counter() - t0)
            return out

        if not body.get("stream"):
            out = await run()
            return JSONResponse(_completion(model, out["answer"] or "", out["x_justenough"]))
        return StreamingResponse(_stream(e, model, req.trace_id, run), media_type="text/event-stream")

    async def _stream(e: Engine, model: str, trace_id: str, run: Any) -> AsyncIterator[str]:
        cid = f"chatcmpl-{trace_id}"
        async with e.rt.bus.subscribe(trace_id) as q:
            task = asyncio.create_task(run())
            while not task.done():
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.25)
                    yield f": je.node {json.dumps(ev.as_dict(), default=str)}\n\n"
                except TimeoutError:
                    yield ": keep-alive\n\n"
            out = task.result()
        answer = out["answer"] or ""
        base = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model}
        yield "data: " + json.dumps(base | {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}) + "\n\n"
        for i in range(0, len(answer), 48):
            yield "data: " + json.dumps(base | {"choices": [{"index": 0, "delta": {"content": answer[i:i + 48]}, "finish_reason": None}]}) + "\n\n"
        yield "data: " + json.dumps(base | {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                           "x_justenough": out["x_justenough"]}, default=str) + "\n\n"
        yield "data: [DONE]\n\n"

    # ------------------------------------------------------------------ product endpoints
    @app.post("/v1/feedback")
    async def feedback(fb: FeedbackIn, _: str = Depends(caller), e: Engine = Depends(eng)) -> dict[str, Any]:
        if not e.feedback(fb.trace_id, fb.correct):
            raise HTTPException(404, "unknown or expired trace id")
        return {"ok": True, "learner": e.learner.status()}

    @app.get("/v1/traces")
    async def traces(limit: int = 50, e: Engine = Depends(eng)) -> dict[str, Any]:
        return {"data": e.recent(min(limit, 500))}

    @app.get("/v1/traces/{trace_id}")
    async def trace(trace_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        rec = e.traces.get(trace_id)
        if rec is None:
            raise HTTPException(404, "unknown or expired trace id")
        return rec.payload | {"question": rec.request.text}

    @app.post("/v1/replay")
    async def replay(r: ReplayIn, request: Request, e: Engine = Depends(eng)) -> dict[str, Any]:
        pol = e.rt.policies.resolve(r.preset, {}, r.policy)
        out = e.what_if(r.trace_id, pol)
        if out is None:
            raise HTTPException(404, "unknown or expired trace id")
        return out

    @app.get("/v1/events")
    async def events(request: Request, e: Engine = Depends(eng)) -> StreamingResponse:
        async def gen() -> AsyncIterator[str]:
            async with e.rt.bus.subscribe() as q:
                while not await request.is_disconnected():
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=10)
                        yield f"data: {json.dumps(ev.as_dict(), default=str)}\n\n"
                    except TimeoutError:
                        yield ": keep-alive\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/v1/status")
    async def status(e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.status()

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(e: Engine = Depends(eng)) -> JSONResponse:
        circuits = e.rt.router.circuit_states()
        ready = any(c["state"] != "open" for c in circuits.values()) if circuits else True
        return JSONResponse({"ready": ready, "cold_start": e.cold, "circuits": circuits}, status_code=200 if ready else 503)

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host=os.environ.get("JE_HOST", "127.0.0.1"), port=int(os.environ.get("JE_PORT", "8000")))


if __name__ == "__main__":
    main()
