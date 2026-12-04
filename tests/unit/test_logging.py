from __future__ import annotations

from justenough.core.logging import _scrub


def test_secrets_scrubbed() -> None:
    ev = _scrub(None, "info", {"api_key": "abc", "msg": "key sk-abcdefghijkl used", "tokens_in": 5})
    assert ev["api_key"] == "***"
    assert "sk-" not in ev["msg"]
    assert ev["tokens_in"] == 5
