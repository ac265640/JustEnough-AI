"""Ollama adapter (local models) over its native HTTP API.

Uses ``/api/chat`` rather than the OpenAI shim because the native response
reports ``load_duration`` (cold-start cost), exact token counts, and the
``think`` toggle for reasoning models. ``keep_alive`` keeps the S model warm.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from justenough.core.errors import ProviderError, ProviderUnavailable
from justenough.core.types import GenResult, Msg, TokenLogprob
from justenough.providers.base import BaseProvider, b64, is_transient_status


class OllamaProvider(BaseProvider):
    local = True

    def __init__(
        self,
        name: str = "ollama",
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
        retries: int = 1,
        max_concurrency: int = 1,
        supports_logprobs: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name, timeout_s=timeout_s, max_concurrency=max_concurrency, retries=retries)
        self.base_url = base_url.rstrip("/")
        self.supports_logprobs = supports_logprobs
        self._client = client or httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s)

    @staticmethod
    def _messages(messages: list[Msg]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            d: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.images:
                d["images"] = [b64(i.data) for i in m.images]
            out.append(d)
        return out

    async def _generate(
        self,
        messages: list[Msg],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        logprobs: bool,
        thinking: bool | None,
        json_mode: bool,
        keep_alive: str | None,
        reasoning_effort: str | None,
    ) -> GenResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._messages(messages),
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if thinking is not None:
            payload["think"] = thinking
        if json_mode:
            payload["format"] = "json"
        if keep_alive:
            payload["keep_alive"] = keep_alive
        if logprobs:
            payload["logprobs"] = True

        t0 = time.perf_counter()
        try:
            resp = await self._client.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise ProviderUnavailable(self.name, f"cannot reach Ollama at {self.base_url}") from exc
        except httpx.TransportError as exc:
            raise ProviderError(self.name, f"transport error: {exc}", transient=True) from exc
        wall_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            raise ProviderError(
                self.name,
                f"HTTP {resp.status_code}: {resp.text[:200]}",
                transient=is_transient_status(resp.status_code),
                status=resp.status_code,
            )
        data = resp.json()
        msg = data.get("message") or {}
        lps = None
        if logprobs and data.get("logprobs"):
            lps = [TokenLogprob(t.get("token", ""), float(t["logprob"])) for t in data["logprobs"]]
        load_ns = data.get("load_duration")
        return GenResult(
            text=msg.get("content", ""),
            model=model,
            provider=self.name,
            tokens_in=int(data.get("prompt_eval_count") or 0),
            tokens_out=int(data.get("eval_count") or 0),
            finish_reason=data.get("done_reason") or "stop",
            latency_ms=wall_ms,
            logprobs=lps,
            load_ms=(load_ns / 1e6) if load_ns is not None else None,
            raw={"thinking": msg.get("thinking")} if msg.get("thinking") else None,
        )

    async def health(self) -> bool:
        try:
            r = await self._client.get("/api/tags", timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[str]:
        r = await self._client.get("/api/tags", timeout=5.0)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    async def aclose(self) -> None:
        await self._client.aclose()
