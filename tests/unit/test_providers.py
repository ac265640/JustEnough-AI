from __future__ import annotations

import httpx
import pytest
import respx

from justenough.core.errors import ProviderError, ProviderUnavailable
from justenough.core.types import ImagePart, Msg
from justenough.providers.ollama import OllamaProvider
from justenough.providers.openai_compat import OpenAICompatProvider

OLLAMA = "http://ollama.test"
CLOUD = "https://cloud.test/v1"


@respx.mock
async def test_ollama_parses_counts_and_load() -> None:
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"content": "Paris."},
                "prompt_eval_count": 12,
                "eval_count": 3,
                "load_duration": 1_500_000_000,
                "done_reason": "stop",
                "logprobs": [{"token": "Paris", "logprob": -0.01}],
            },
        )
    )
    p = OllamaProvider(base_url=OLLAMA, supports_logprobs=True)
    res = await p.generate([Msg("user", "hi")], model="qwen3:1.7b", logprobs=True, thinking=False, keep_alive="1h")
    body = route.calls[0].request.content
    assert b'"think":false' in body.replace(b" ", b"")
    assert b'"keep_alive":"1h"' in body.replace(b" ", b"")
    assert (res.text, res.tokens_in, res.tokens_out) == ("Paris.", 12, 3)
    assert res.load_ms == pytest.approx(1500)
    assert res.cold
    assert res.logprobs and res.logprobs[0].logprob == pytest.approx(-0.01)
    await p.aclose()


@respx.mock
async def test_ollama_unreachable_is_typed() -> None:
    respx.post(f"{OLLAMA}/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    p = OllamaProvider(base_url=OLLAMA)
    with pytest.raises(ProviderUnavailable):
        await p.generate([Msg("user", "hi")], model="m")


@respx.mock
async def test_openai_compat_parses_usage_and_sends_images() -> None:
    route = respx.post(f"{CLOUD}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "big-001",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 7},
            },
        )
    )
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key="k")
    res = await p.generate([Msg("user", "what is this", images=[ImagePart(b"\x89PNG", "image/png")])], model="big")
    sent = route.calls[0].request
    assert sent.headers["authorization"] == "Bearer k"
    assert b"data:image/png;base64," in sent.content
    assert (res.tokens_in, res.tokens_out, res.model) == (50, 7, "big-001")


@respx.mock
async def test_openai_compat_retries_once_on_429() -> None:
    route = respx.post(f"{CLOUD}/chat/completions").mock(
        side_effect=[
            httpx.Response(429, text="slow down"),
            httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}}),
        ]
    )
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key="k")
    res = await p.generate([Msg("user", "hi")], model="m")
    assert res.text == "ok"
    assert route.call_count == 2


@respx.mock
async def test_openai_compat_auth_failure_not_retried() -> None:
    route = respx.post(f"{CLOUD}/chat/completions").mock(return_value=httpx.Response(401, text="bad key"))
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key="k")
    with pytest.raises(ProviderUnavailable):
        await p.generate([Msg("user", "hi")], model="m")
    assert route.call_count == 1


async def test_missing_key_is_unavailable() -> None:
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key=None)
    with pytest.raises(ProviderUnavailable):
        await p.generate([Msg("user", "hi")], model="m")
    assert not await p.health()


@respx.mock
async def test_bad_request_is_not_transient() -> None:
    respx.post(f"{CLOUD}/chat/completions").mock(return_value=httpx.Response(400, text="bad"))
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key="k")
    with pytest.raises(ProviderError) as ei:
        await p.generate([Msg("user", "hi")], model="m")
    assert not ei.value.transient


@respx.mock
async def test_hidden_thinking_tokens_are_billed() -> None:
    respx.post(f"{CLOUD}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Paris"}}],
                "usage": {"prompt_tokens": 41, "completion_tokens": 2, "total_tokens": 114},
            },
        )
    )
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key="k")
    res = await p.generate([Msg("user", "q")], model="m", reasoning_effort="low")
    assert res.tokens_out == 73
    assert res.reasoning_tokens == 71


@respx.mock
async def test_free_tier_pacing_is_per_model() -> None:
    import asyncio
    import time

    respx.post(f"{CLOUD}/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})
    )
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key="k", min_interval_s=0.2)
    t0 = time.monotonic()
    await asyncio.gather(*(p.generate([Msg("user", "hi")], model="a") for _ in range(3)))
    same = time.monotonic() - t0
    assert same >= 0.38  # three calls to one model: two full gaps
    t0 = time.monotonic()
    await asyncio.gather(p.generate([Msg("user", "hi")], model="b"), p.generate([Msg("user", "hi")], model="c"))
    assert time.monotonic() - t0 < 0.15  # different models do not wait for each other


@respx.mock
async def test_reasoning_chunks_keep_only_answer_text() -> None:
    body = {"choices": [{"message": {"content": [
        {"type": "thinking", "thinking": [{"type": "text", "text": "let me think"}]},
        {"type": "text", "text": "42"},
    ]}}], "usage": {"prompt_tokens": 3, "completion_tokens": 9}}
    respx.post(f"{CLOUD}/chat/completions").mock(return_value=httpx.Response(200, json=body))
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key="k")
    res = await p.generate([Msg("user", "hi")], model="m")
    assert res.text == "42"


@respx.mock
async def test_keys_rotate_and_spent_key_is_skipped() -> None:
    seen: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        key = request.headers["authorization"].removeprefix("Bearer ")
        seen.append(key)
        if key == "k1":
            return httpx.Response(429, text="You exceeded your current quota")
        return httpx.Response(200, json={"choices": [{"message": {"content": key}}], "usage": {}})

    respx.post(f"{CLOUD}/chat/completions").mock(side_effect=reply)
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key=None, api_keys=["k1", "k2"])
    first = await p.generate([Msg("user", "hi")], model="m")
    second = await p.generate([Msg("user", "hi")], model="m")
    assert (first.text, second.text) == ("k2", "k2")
    assert seen == ["k1", "k2", "k2"]  # k1 tried once, then skipped while its quota is spent
    other = await p.generate([Msg("user", "hi")], model="other")  # quotas are per model
    assert other.text == "k2" and seen[-2:] == ["k1", "k2"]


@respx.mock
async def test_all_keys_spent_is_unavailable() -> None:
    respx.post(f"{CLOUD}/chat/completions").mock(return_value=httpx.Response(429, text="quota per day"))
    p = OpenAICompatProvider("cloud", base_url=CLOUD, api_key=None, api_keys=["a", "b"])
    with pytest.raises(ProviderUnavailable):
        await p.generate([Msg("user", "hi")], model="m")


def test_strip_thought_keeps_only_the_answer() -> None:
    from justenough.providers.base import strip_thought

    assert strip_thought("<thought>step 1\nstep 2</thought>The answer is **6:15 pm**.") == "The answer is **6:15 pm**."
    assert strip_thought("<thought>cut off by max_tokens") == ""
    assert strip_thought("plain answer") == "plain answer"
