"""Live checks against configured providers. Run with ``make test-all``."""

from __future__ import annotations

import pytest

from justenough.core.config import load_settings
from justenough.core.types import Msg
from justenough.providers.registry import ModelRouter

pytestmark = pytest.mark.integration

SETTINGS = load_settings()


@pytest.mark.parametrize("role", SETTINGS.configured_roles())
async def test_role_answers(role: str) -> None:
    router = ModelRouter.from_settings(SETTINGS)
    try:
        res = await router.call(role, [Msg("user", "Say OK.")], max_tokens=16)
        assert res.text.strip()
        assert res.latency_ms > 0
    finally:
        await router.aclose()
