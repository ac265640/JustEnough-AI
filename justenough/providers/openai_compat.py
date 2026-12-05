"""Adapter for any OpenAI-compatible ``/chat/completions`` endpoint.

Covers OpenAI, Groq, OpenRouter, DeepSeek, Together, Gemini's OpenAI
endpoint and similar. Talking HTTP directly (rather than one SDK per vendor)
keeps a single, auditable code path for metering and error typing.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from justenough.core.errors import ProviderError, ProviderUnavailable
from justenough.core.types import GenResult, Msg, TokenLogprob
from justenough.providers.base import BaseProvider, b64, is_transient_status, strip_thought


class OpenAICompatProvider(BaseProvider):
    local = False

    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        api_key: str | None,
        api_keys: list[str] | None = None,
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
        self._keys = list(api_keys or ([api_key] if api_key else []))
        self._has_key = bool(self._keys)
        self._next: dict[str, int] = {}  # per-model round-robin position
        self._spent: dict[tuple[str, int], float] = {}  # (model, key index) -> quota retry time
        headers = {"Content-Type": "application/json", **(extra_headers or {})}
        self._client = client or httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s, headers=headers)

    SPENT_DAILY_S = 3600.0  # a key whose daily quota is spent is skipped for an hour
    SPENT_RATE_S = 20.0  # a key that hit a per-minute limit is skipped briefly

    def _pick_key(self, model: str) -> int | None:
        """Round-robin across keys for this model, skipping spent ones."""
        now = time.monotonic()
        n = len(self._keys)
        start = self._next.get(model, 0)
        for i in range(n):
            idx = (start + i) % n
            if self._spent.get((model, idx), 0.0) <= now:
                self._next[model] = idx + 1
                return idx
        return None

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

        while True:
            idx = self._pick_key(model)
            if idx is None:
                wait = min(t for (m, _), t in self._spent.items() if m == model) - time.monotonic()
                if wait > self.SPENT_RATE_S:
                    raise ProviderUnavailable(self.name, f"every key's daily quota is spent for {model} (HTTP 429)", status=429)
                await asyncio.sleep(max(wait, 0.0))  # every key is only rate-limited: wait for the first to free up
                continue
            t0 = time.perf_counter()
            try:
                resp = await self._client.post(
                    "/chat/completions", json=payload, headers={"Authorization": f"Bearer {self._keys[idx]}"}
                )
            except httpx.ConnectError as exc:
                raise ProviderUnavailable(self.name, f"cannot reach {self.base_url}") from exc
            except httpx.TransportError as exc:
                raise ProviderError(self.name, f"transport error: {exc}", transient=True) from exc
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 429:
                break
            daily = "per day" in resp.text or "PerDay" in resp.text or "exceeded your current quota" in resp.text
            if len(self._keys) == 1:
                if daily:
                    raise ProviderUnavailable(self.name, "daily quota exhausted (HTTP 429)", status=429)
                break  # per-minute limit on the only key: let the retry loop back off
            self._spent[(model, idx)] = time.monotonic() + (self.SPENT_DAILY_S if daily else self.SPENT_RATE_S)
            # another key may still have quota: try it at once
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
        if "<thought>" in content or "<think>" in content:
            content = strip_thought(content)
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
            r = await self._client.get("/models", timeout=5.0, headers={"Authorization": f"Bearer {self._keys[0]}"})
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()
