from __future__ import annotations

from pathlib import Path

import pytest

from justenough.core.pricing import PricingTable


def test_cloud_cost(pricing: PricingTable) -> None:
    # 1,000 in at $1/M + 500 out at $4/M = 0.001 + 0.002
    assert pricing.cloud_cost("cloud", "big", 1000, 500) == pytest.approx(0.003)


def test_unknown_model_raises(pricing: PricingTable) -> None:
    with pytest.raises(KeyError):
        pricing.cloud_cost("cloud", "missing", 1, 1)


def test_shadow_cost_scales_with_time(pricing: PricingTable) -> None:
    assert pricing.shadow_cost(2000) == pytest.approx(0.002)
    assert pricing.shadow_cost(-5) == 0.0


def test_negative_rate_rejected() -> None:
    with pytest.raises(ValueError):
        PricingTable({}, local_usd_per_second=-1)


def test_load_from_file(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(
        "local_shadow: {usd_per_second: 0.5}\n"
        "models:\n  g/m: {input_per_mtok: 2, output_per_mtok: 8, verified_on: '2026-12-05'}\n"
    )
    t = PricingTable.from_file(f)
    assert t.has("g", "m")
    assert t.price("g", "m").verified_on == "2026-12-05"  # type: ignore[union-attr]
    assert t.local_usd_per_second == 0.5


def test_aliases_share_one_price(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(
        "models:\n  mistral/small-latest: {input_per_mtok: 1, output_per_mtok: 3, aliases: [small-2506]}\n"
    )
    t = PricingTable.from_file(f)
    assert t.cloud_cost("mistral", "small-2506", 1_000_000, 0) == pytest.approx(1.0)
    assert t.has("mistral", "small-latest")
