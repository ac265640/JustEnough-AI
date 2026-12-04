from __future__ import annotations

import pytest
from pydantic import ValidationError

from justenough.core.config import load_settings
from justenough.core.policy import InferencePolicy, PolicyRegistry
from justenough.core.types import PrivacyLevel


@pytest.fixture
def registry() -> PolicyRegistry:
    return load_settings().policies()


def test_default_config_presets_load(registry: PolicyRegistry) -> None:
    assert {"economy", "balanced", "strict", "speed", "private"} <= set(registry.names())
    assert registry.get(None).name == "balanced"


def test_private_preset_is_local_only(registry: PolicyRegistry) -> None:
    p = registry.get("private")
    assert p.privacy is PrivacyLevel.LOCAL_ONLY
    assert not p.allow_cloud


def test_headers_override_preset(registry: PolicyRegistry) -> None:
    p = registry.resolve(
        headers={"X-JE-Policy": "strict", "X-JE-Alpha": "0.05", "X-JE-Privacy": "pii-redact"}
    )
    assert p.name == "strict"
    assert p.alpha == pytest.approx(0.05)
    assert p.privacy is PrivacyLevel.PII_REDACT
    assert p.allow_abstain  # inherited from strict


def test_body_beats_headers(registry: PolicyRegistry) -> None:
    p = registry.resolve(headers={"x-je-max-cost-usd": "0.5"}, body={"max_cost_usd": 0.001})
    assert p.max_cost_usd == pytest.approx(0.001)


def test_invalid_alpha_rejected() -> None:
    with pytest.raises(ValidationError):
        InferencePolicy(alpha=0.0)
    with pytest.raises(ValidationError):
        InferencePolicy().merged({"alpha": "0.9"})


def test_unknown_preset_raises(registry: PolicyRegistry) -> None:
    with pytest.raises(KeyError):
        registry.get("nope")


def test_policy_is_immutable() -> None:
    p = InferencePolicy()
    with pytest.raises(ValidationError):
        p.alpha = 0.2  # type: ignore[misc]


def test_privacy_ordering() -> None:
    assert PrivacyLevel.PUBLIC.rank < PrivacyLevel.LOCAL_ONLY.rank
    assert PrivacyLevel.PII_REDACT.allows_cloud
