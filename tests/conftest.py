from __future__ import annotations

from pathlib import Path

import pytest

from justenough.core.pricing import ModelPrice, PricingTable


@pytest.fixture
def pricing() -> PricingTable:
    return PricingTable(
        {"cloud/big": ModelPrice(input_per_mtok=1.0, output_per_mtok=4.0, verified_on="2026-12-05")},
        local_usd_per_second=0.001,
    )


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    return f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"
