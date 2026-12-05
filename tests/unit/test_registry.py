from __future__ import annotations

from typing import Any

import pytest

from justenough.core.config import RoleConfig
from justenough.core.errors import ProviderError, ProviderUnavailable
from justenough.core.types import GenResult, Msg
from justenough.providers.registry import ModelRouter


class FakeProvider:
    supports_logprobs = False

    def __init__(self, name: str, local: bool, fail: bool = False) -> None:
        self.name, self.local, self.fail = name, local, fail
        self.calls: list[dict[str, Any]] = []

    async def generate(self, messages: list[Msg], **kw: Any) -> GenResult:
        self.calls.append(kw)
        if self.fail:
            raise ProviderError(self.name, "503 high demand", transient=True)
        return GenResult("ok", model=kw["model"], provider=self.name)

    async def health(self) -> bool:
        return not self.fail

    async def aclose(self) -> None:
        return None


def _router(cloud_fails: bool) -> tuple[ModelRouter, FakeProvider, FakeProvider]:
    cloud, local = FakeProvider("cloud", False, cloud_fails), FakeProvider("local", True)
    roles = {
        "L": RoleConfig(provider="cloud", model="big", reasoning_effort="low", fallbacks=["M"]),
        "M": RoleConfig(provider="cloud", model="mid", fallbacks=["M_local"]),
        "M_local": RoleConfig(provider="local", model="qwen", keep_alive="1h"),
    }
    return ModelRouter({"cloud": cloud, "local": local}, roles), cloud, local  # type: ignore[dict-item]


def test_chain_is_transitive_and_privacy_filtered() -> None:
    router, *_ = _router(False)
    assert router.chain("L") == ["L", "M", "M_local"]
    assert router.chain("L", allow_cloud=False) == ["M_local"]


async def test_role_defaults_passed_per_locality() -> None:
    router, cloud, local = _router(False)
    await router.call("L", [Msg("user", "q")])
    await router.call("M_local", [Msg("user", "q")])
    assert cloud.calls[0]["reasoning_effort"] == "low" and cloud.calls[0]["keep_alive"] is None
    assert local.calls[0]["keep_alive"] == "1h" and local.calls[0]["reasoning_effort"] is None


async def test_failover_reaches_local() -> None:
    router, cloud, _ = _router(True)
    served, res = await router.call_with_failover("L", [Msg("user", "q")])
    assert served == "M_local" and res.model == "qwen"
    assert len(cloud.calls) == 2


async def test_failover_respects_local_only() -> None:
    router, cloud, _ = _router(False)
    served, _ = await router.call_with_failover("L", [Msg("user", "q")], allow_cloud=False)
    assert served == "M_local" and not cloud.calls


async def test_all_fail_raises_last_error() -> None:
    router, _, local = _router(True)
    local.fail = True
    with pytest.raises(ProviderError):
        await router.call_with_failover("L", [Msg("user", "q")])


async def test_empty_chain_unavailable() -> None:
    router, *_ = _router(False)
    router.roles["X"] = RoleConfig(provider="cloud", model="x")
    with pytest.raises(ProviderUnavailable):
        await router.call_with_failover("X", [Msg("user", "q")], allow_cloud=False)


async def test_quota_429_does_not_open_breaker() -> None:
    import contextlib

    from justenough.core.errors import ProviderError
    from justenough.executor.circuit import CircuitBreaker, CircuitState, GuardedProvider

    class QuotaProvider:
        name, local, supports_logprobs = "cloud", False, False

        async def generate(self, messages, **kw):  # type: ignore[no-untyped-def]
            raise ProviderError("cloud", "quota", status=429)

    g = GuardedProvider(QuotaProvider(), CircuitBreaker("cloud"))
    for _ in range(10):
        with contextlib.suppress(ProviderError):
            await g.generate([])
    assert g.breaker.state is CircuitState.CLOSED


async def test_thinking_request_goes_to_think_model_without_effort_param() -> None:
    cloud = FakeProvider("cloud", False)
    roles = {"M": RoleConfig(provider="cloud", model="small", supports_reasoning_effort=False, think_model="thinker")}
    router = ModelRouter({"cloud": cloud}, roles)  # type: ignore[dict-item]
    await router.call("M", [Msg("user", "q")])
    await router.call("M", [Msg("user", "q")], reasoning_effort="medium")
    assert [(c["model"], c["reasoning_effort"]) for c in cloud.calls] == [("small", None), ("thinker", None)]


async def test_failover_limits_retries_and_caps_time_under_a_deadline() -> None:
    router, cloud, local = _router(True)
    await router.call_with_failover("L", [Msg("user", "q")])
    assert [c.get("retries") for c in cloud.calls] == [1, 1]  # roles with a fallback retry once at most
    assert "retries" not in local.calls[0]  # the last role keeps the provider's own retry count
    router, cloud, _ = _router(True)
    await router.call_with_failover("L", [Msg("user", "q")], budget_ms=8000)
    assert all(c["retries"] == 0 and c["attempt_timeout_s"] <= 4.5 for c in cloud.calls)
