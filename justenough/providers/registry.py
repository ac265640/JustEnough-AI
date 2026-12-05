"""Builds provider instances from config and resolves model roles.

``ModelRouter.call(role, messages)`` is the one entry point the rest of the
engine uses to reach a model: it looks up the role's provider and model,
applies role defaults (max tokens, keep-alive, thinking) and returns the
provider's ``GenResult``.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import Any

from justenough.core.config import ProviderConfig, RoleConfig, Settings
from justenough.core.errors import ConfigError, ProviderError, ProviderUnavailable
from justenough.core.logging import get_logger
from justenough.core.types import GenResult, Msg
from justenough.providers.base import LLMProvider, strip_thought
from justenough.providers.ollama import OllamaProvider
from justenough.providers.openai_compat import OpenAICompatProvider

FAILOVER_RESERVE_S = 3.5  # time left for the next role in a chain (Groq's pacing alone can take 3 s)

log = get_logger(__name__)


def build_provider(name: str, cfg: ProviderConfig) -> LLMProvider:
    if cfg.kind == "ollama":
        return OllamaProvider(
            name,
            base_url=cfg.base_url,
            timeout_s=cfg.timeout_s,
            retries=cfg.retries,
            max_concurrency=cfg.max_concurrency,
            supports_logprobs=cfg.supports_logprobs,
        )
    if cfg.kind == "openai_compat":
        return OpenAICompatProvider(
            name,
            base_url=cfg.base_url,
            api_key=cfg.api_key(),
            api_keys=cfg.api_keys(),
            timeout_s=cfg.timeout_s,
            retries=cfg.retries,
            max_concurrency=cfg.max_concurrency,
            supports_logprobs=cfg.supports_logprobs,
            extra_headers=cfg.extra_headers,
            min_interval_s=cfg.min_interval_s,
        )
    raise ConfigError(f"unknown provider kind {cfg.kind!r} for {name!r}")


@dataclass(slots=True)
class ResolvedRole:
    name: str
    provider: LLMProvider
    cfg: RoleConfig

    @property
    def model(self) -> str:
        return self.cfg.model

    @property
    def local(self) -> bool:
        return self.provider.local


class ModelRouter:
    failover: bool = True  # benchmark labelling turns role fallbacks off to measure each role as-is
    response_cache: Any = None  # optional ResponseCache (benchmark harness only)
    cache_only: bool = False  # snapshot mode: a call not already recorded fails instead of going live

    def __init__(self, providers: dict[str, LLMProvider], roles: dict[str, RoleConfig]) -> None:
        missing = {r.provider for r in roles.values()} - providers.keys()
        if missing:
            raise ConfigError(f"roles reference unknown providers: {sorted(missing)}")
        self.providers = providers
        self.roles = roles

    @classmethod
    def from_settings(cls, settings: Settings, guarded: bool = True) -> ModelRouter:
        """Build providers; by default each is wrapped in a circuit breaker."""
        from justenough.executor.circuit import CircuitBreaker, GuardedProvider

        used = {r.provider for r in settings.roles.values()}
        providers: dict[str, LLMProvider] = {}
        for n in used:
            p = build_provider(n, settings.providers[n])
            providers[n] = GuardedProvider(p, CircuitBreaker(n)) if guarded else p
        return cls(providers, settings.roles)

    def inject_fault(self, provider: str, fault: Any | None) -> None:
        """Enable (or clear with None) fault injection on a guarded provider."""
        p = self.providers[provider]
        if not hasattr(p, "fault"):
            raise ConfigError(f"provider {provider!r} is not guarded; build the router with guarded=True")
        p.fault = fault

    def circuit_states(self) -> dict[str, dict[str, Any]]:
        return {n: p.breaker.snapshot() for n, p in self.providers.items() if hasattr(p, "breaker")}

    def role(self, name: str) -> ResolvedRole:
        try:
            cfg = self.roles[name]
        except KeyError as exc:
            raise ConfigError(f"unknown role {name!r}; known: {sorted(self.roles)}") from exc
        return ResolvedRole(name, self.providers[cfg.provider], cfg)

    async def call(self, role: str, messages: list[Msg], **overrides: Any) -> GenResult:
        """Call exactly one role. Errors propagate (typed)."""
        r = self.role(role)
        retries = overrides.pop("retries", None)
        cap_s = overrides.pop("cap_s", None)
        kwargs: dict[str, Any] = {
            "model": r.cfg.model,
            "max_tokens": r.cfg.max_tokens,
            "thinking": r.cfg.thinking if r.local else None,
            "keep_alive": r.cfg.keep_alive if r.local else None,
            "reasoning_effort": None if r.local else r.cfg.reasoning_effort,
            "cache_salt": overrides.pop("cache_salt", None),
        }
        salt = kwargs.pop("cache_salt", None)
        kwargs.update(overrides)
        kwargs.pop("cache_salt", None)
        if not r.local and not r.cfg.supports_reasoning_effort:
            if kwargs.get("reasoning_effort") and overrides.get("reasoning_effort") and r.cfg.think_model:
                kwargs["model"] = r.cfg.think_model
            kwargs["reasoning_effort"] = None
        key = None
        if self.response_cache is not None:
            from justenough.providers.response_cache import cache_key

            key = cache_key(r.provider.name, messages, {**kwargs, "salt": salt})
            if (hit := self.response_cache.get(key)) is not None:
                if "<thought>" in hit.text or "<think>" in hit.text:  # recorded before thought-stripping existed
                    hit = dataclasses.replace(hit, text=strip_thought(hit.text))
                return hit  # type: ignore[no-any-return]
            if self.cache_only:
                raise ProviderUnavailable(r.provider.name, "not recorded (cache-only snapshot)")
        if retries is not None:
            kwargs["retries"] = retries
        timeout = min((t for t in (r.cfg.timeout_s, cap_s) if t is not None), default=None)
        if timeout is None:
            res = await r.provider.generate(messages, **kwargs)
        else:  # the role's cap applies per attempt, not to queueing or pacing
            res = await r.provider.generate(messages, **kwargs, attempt_timeout_s=timeout)
        if key is not None:
            self.response_cache.put(key, res)
        return res

    def chain(self, role: str, *, allow_cloud: bool = True) -> list[str]:
        """The role followed by its fallbacks (depth-first, no repeats), privacy-filtered."""
        out: list[str] = []
        stack = [role]
        while stack:
            name = stack.pop(0)
            if name in out or name not in self.roles:
                continue
            out.append(name)
            if self.failover:
                stack.extend(self.roles[name].fallbacks)
        return [n for n in out if allow_cloud or self.role(n).local]

    async def call_with_failover(
        self, role: str, messages: list[Msg], *, allow_cloud: bool = True, budget_ms: float | None = None, **overrides: Any
    ) -> tuple[str, GenResult]:
        """Try the role, then its fallbacks, on provider errors.

        Returns the role that actually served the call so the trace records it.
        ``max_tokens`` overrides carry over; model-specific overrides do not.

        ``budget_ms`` is the time the request has left. A role with a fallback is
        then cut off early enough (``FAILOVER_RESERVE_S`` before the deadline)
        for the fallback to answer, instead of the whole request timing out on
        a slow first choice.
        """
        end = time.monotonic() + budget_ms / 1000.0 if budget_ms is not None and budget_ms != float("inf") else None
        chain = self.chain(role, allow_cloud=allow_cloud)
        if not chain:
            raise ProviderUnavailable(role, "no role in the fallback chain satisfies the privacy policy")
        last: ProviderError | None = None
        for i, name in enumerate(chain):
            try:
                # Every role but the last retries a transient error once, then hands over to the next.
                extra: dict[str, Any] = {"retries": 1} if i < len(chain) - 1 else {}
                if end is not None and i < len(chain) - 1:
                    # under a deadline the next role is the retry: a second attempt on a slow model would eat its time
                    extra.update(cap_s=max(1.0, end - time.monotonic() - FAILOVER_RESERVE_S), retries=0)
                return name, await self.call(name, messages, **overrides, **extra)
            except ProviderError as exc:
                log.warning("role_failover", role=name, next=chain[chain.index(name) + 1 :][:1], error=str(exc)[:160])
                last = exc
        assert last is not None
        raise last

    async def aclose(self) -> None:
        for p in self.providers.values():
            await p.aclose()
