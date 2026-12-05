"""Adapter for any OpenAI-compatible ``/chat/completions`` endpoint.

Covers OpenAI, Groq, OpenRouter, DeepSeek, Together, Gemini's OpenAI
endpoint and similar. Talking HTTP directly (rather than one SDK per vendor)
keeps a single, auditable code path for metering and error typing.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from justenough.core.errors import ProviderError, ProviderUnavailable
from justenough.core.types import GenResult, Msg, TokenLogprob
from justenough.providers.base import BaseProvider, b64, is_transient_status


class OpenAICompatProvider(BaseProvider):
    local = False

    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        api_key: str | None,
        timeout_s: float = 60.0,
        retries: int = 1,
        max_concurrency: int = 8,
        supports_logprobs: bool = False,
        extra_headers: dict[str, str] | None = None,
        min_interval_s: float = 0.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            name, timeout_s=timeout_s, max_concurrency=max_concurrency, retries=retries, min_interval_s=min_interval_s
        )
        self.base_url = base_url.rstrip("/")
        self.supports_logprobs = supports_logprobs
        self._has_key = bool(api_key)
        headers = {"Content-Type": "application/json", **(extra_headers or {})}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = client or httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s, headers=headers)

    @staticmethod
    def _messages(messages: list[Msg]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if not m.images:
                out.append({"role": m.role, "content": m.content})
                continue
            parts: list[dict[str, Any]] = [{"type": "text", "text": m.content}]
            for img in m.images:
                parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:{img.mime};base64,{b64(img.data)}"}}
                )
            out.append({"role": m.role, "content": parts})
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
        if not self._has_key:
            raise ProviderUnavailable(self.name, "no API key configured")
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._messages(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if logprobs:
            payload["logprobs"] = True
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        t0 = time.perf_counter()
        try:
            resp = await self._client.post("/chat/completions", json=payload)
        except httpx.ConnectError as exc:
            raise ProviderUnavailable(self.name, f"cannot reach {self.base_url}") from exc
        except httpx.TransportError as exc:
            raise ProviderError(self.name, f"transport error: {exc}", transient=True) from exc
        wall_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code == 429 and ("per day" in resp.text or "PerDay" in resp.text):
            raise ProviderUnavailable(self.name, "daily quota exhausted (HTTP 429)", status=429)
        if resp.status_code in (401, 403):
            raise ProviderUnavailable(self.name, f"auth failed (HTTP {resp.status_code})", status=resp.status_code)
        if resp.status_code != 200:
            raise ProviderError(
                self.name,
                f"HTTP {resp.status_code}: {resp.text[:200]}",
                transient=is_transient_status(resp.status_code),
                status=resp.status_code,
            )
        data = resp.json()
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError) as exc:
            raise ProviderError(self.name, f"malformed response: {str(data)[:200]}") from exc
        usage = data.get("usage") or {}
        lps = None
        lp_block = choice.get("logprobs") or {}
        if logprobs and lp_block.get("content"):
            lps = [TokenLogprob(t.get("token", ""), float(t["logprob"])) for t in lp_block["content"]]
        content = (choice.get("message") or {}).get("content") or ""
        if isinstance(content, list):
            # Reasoning models (Mistral Magistral) return typed chunks: keep the
            # answer text, drop the thinking chunks.
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
        tokens_in = int(usage.get("prompt_tokens") or 0)
        visible_out = int(usage.get("completion_tokens") or 0)
        # Thinking models bill hidden reasoning tokens that some OpenAI-compatible
        # endpoints leave out of completion_tokens but include in total_tokens.
        # Bill what the provider bills: everything that is not prompt.
        tokens_out = max(visible_out, int(usage.get("total_tokens") or 0) - tokens_in)
        return GenResult(
            text=content,
            model=str(data.get("model", model)).removeprefix("models/"),
            provider=self.name,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            reasoning_tokens=tokens_out - visible_out,
            finish_reason=choice.get("finish_reason") or "stop",
            latency_ms=wall_ms,
            logprobs=lps,
        )

    async def health(self) -> bool:
        if not self._has_key:
            return False
        try:
            r = await self._client.get("/models", timeout=5.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
