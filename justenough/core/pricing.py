"""Pricing table and local shadow price.

Cloud models are priced per million input and output tokens, verified from
the provider's public pricing page on a recorded date. Local models have no
bill, but treating them as free would distort every trade-off the planner
makes, so they carry a *shadow price*: measured wall-clock seconds times a
configurable rate. Shadow cost is always reported separately from real spend.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    verified_on: str | None = None
    source: str | None = None

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input_per_mtok + tokens_out * self.output_per_mtok) / 1_000_000


class PricingTable:
    def __init__(
        self,
        prices: dict[str, ModelPrice],
        local_usd_per_second: float,
    ) -> None:
        if local_usd_per_second < 0:
            raise ValueError("local_usd_per_second must be non-negative")
        self._prices = prices
        self.local_usd_per_second = local_usd_per_second

    @classmethod
    def from_file(cls, path: Path) -> PricingTable:
        with path.open() as fh:
            raw: dict[str, Any] = yaml.safe_load(fh) or {}
        prices = {
            key: ModelPrice(
                input_per_mtok=float(v["input_per_mtok"]),
                output_per_mtok=float(v["output_per_mtok"]),
                verified_on=v.get("verified_on"),
                source=v.get("source"),
            )
            for key, v in (raw.get("models") or {}).items()
        }
        # "aliases" lets one entry price both a moving alias (mistral-small-latest)
        # and the dated model id the provider echoes back in its response.
        for key, v in (raw.get("models") or {}).items():
            provider = key.split("/", 1)[0]
            for alias in v.get("aliases") or []:
                prices.setdefault(f"{provider}/{alias}", prices[key])
        return cls(prices, float(raw.get("local_shadow", {}).get("usd_per_second", 0.0)))

    @staticmethod
    def key(provider: str, model: str) -> str:
        return f"{provider}/{model}"

    def has(self, provider: str, model: str) -> bool:
        return self.key(provider, model) in self._prices

    def price(self, provider: str, model: str) -> ModelPrice | None:
        return self._prices.get(self.key(provider, model))

    def cloud_cost(self, provider: str, model: str, tokens_in: int, tokens_out: int) -> float:
        p = self.price(provider, model)
        if p is None:
            raise KeyError(
                f"no price for {self.key(provider, model)}; add it to configs/pricing.yaml"
            )
        return p.cost(tokens_in, tokens_out)

    def shadow_cost(self, wall_ms: float) -> float:
        return max(wall_ms, 0.0) / 1000.0 * self.local_usd_per_second
