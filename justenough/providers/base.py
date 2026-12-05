"""Provider interface shared by every model backend.

Every model role (local or cloud) is reached through ``LLMProvider.generate``
so the executor, meter and benchmark harness never special-case a vendor.
Concrete adapters implement ``_generate``; this base class adds a
per-provider concurrency limit, typed timeout errors and a single jittered
retry on transient failures.
"""

from __future__ import annotations

import asyncio
import base64
import random
import re
import time
from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from justenough.core.errors import ProviderError, ProviderTimeout
from justenough.core.logging import get_logger
from justenough.core.types import GenResult, Msg

log = get_logger(__name__)


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    local: bool
    supports_logprobs: bool

    async def generate(
        self,
        messages: list[Msg],
        *,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        logprobs: bool = False,
        thinking: bool | None = None,
        json_mode: bool = False,
        keep_alive: str | None = None,
        reasoning_effort: str | None = None,
        attempt_timeout_s: float | None = None,
    ) -> GenResult: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...


class BaseProvider(ABC):
    name: str
    local: bool = False
    supports_logprobs: bool = False

    def __init__(
        self, name: str, *, timeout_s: float, max_concurrency: int, retries: int = 1, min_interval_s: float = 0.0
    ) -> None:
        self.name = name
        self.timeout_s = timeout_s
        self.retries = retries
        self.min_interval_s = min_interval_s
        self._sem = asyncio.Semaphore(max_concurrency)
        self._pace: dict[str, tuple[asyncio.Lock, list[float]]] = {}

    async def _wait_turn(self, model: str) -> None:
        """Space calls to one model at least ``min_interval_s`` apart.

        Free tiers limit requests per second per model (Mistral: 1 rps), so
        pacing is per model: two roles on different models of one provider
        do not slow each other down.
        """
        if self.min_interval_s <= 0:
            return
        lock, last = self._pace.setdefault(model, (asyncio.Lock(), [0.0]))
        async with lock:
            now = time.monotonic()
            if (wait := last[0] + self.min_interval_s - now) > 0:
                await asyncio.sleep(wait)
            last[0] = time.monotonic()

    async def generate(
        self,
        messages: list[Msg],
        *,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        logprobs: bool = False,
        thinking: bool | None = None,
        json_mode: bool = False,
        keep_alive: str | None = None,
        reasoning_effort: str | None = None,
        attempt_timeout_s: float | None = None,
        retries: int | None = None,
    ) -> GenResult:
        """Generate with retries.

        ``retries`` lowers the provider's retry count for one call: a role with a
        fallback retries once and then fails over instead of spending the
        request's deadline on a busy endpoint.

        ``attempt_timeout_s`` (a role's tighter cap) bounds each HTTP attempt
        only; time spent queued behind the concurrency limit or free-tier
        pacing does not count against it.
        """
        per_attempt = attempt_timeout_s or self.timeout_s
        attempt = 0
        while True:
            try:
                async with self._sem:
                    await self._wait_turn(model)
                    return await asyncio.wait_for(
                        self._generate(
                            messages,
                            model=model,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            logprobs=logprobs and self.supports_logprobs,
                            thinking=thinking,
                            json_mode=json_mode,
                            keep_alive=keep_alive,
                            reasoning_effort=reasoning_effort,
                        ),
                        timeout=per_attempt,
                    )
            except TimeoutError as exc:
                err: ProviderError = ProviderTimeout(self.name, per_attempt)
                cause: BaseException = exc
            except ProviderError as exc:
                err, cause = exc, exc
            if not err.transient or attempt >= (self.retries if retries is None else min(retries, self.retries)):
                raise err from cause
            attempt += 1
            delay = 0.25 * (2**attempt) * (0.5 + random.random())
            if getattr(err, "status", None) == 429:  # per-second/minute limit: back off well past the window
                delay = max(delay, 1.0 * attempt + 2 * self.min_interval_s)
            log.warning("provider_retry", provider=self.name, model=model, attempt=attempt, delay_s=round(delay, 2), error=str(err))
            await asyncio.sleep(delay)

    @abstractmethod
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
    ) -> GenResult: ...

    @abstractmethod
    async def health(self) -> bool: ...

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


_THOUGHT = re.compile(r"<(thought|think)>.*?</\1>", re.S)
_OPEN_THOUGHT = re.compile(r"<(thought|think)>", re.S)


def strip_thought(text: str) -> str:
    """Remove inline reasoning blocks some open models emit in the answer.

    Gemma 4 on the Gemini API writes ``<thought>...</thought>`` before its
    answer. Only the text after the block is the answer; a block that never
    closes (cut off by max_tokens) means no answer was given.
    """
    out = _THOUGHT.sub("", text)
    if _OPEN_THOUGHT.search(out):
        out = out[: _OPEN_THOUGHT.search(out).start()]  # type: ignore[union-attr]
    return out.strip()


def is_transient_status(status: int) -> bool:
    return status in (408, 409, 425, 429) or status >= 500
