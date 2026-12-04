"""Runtime assembly: one place that wires config, providers, nodes and runner.

Everything that executes requests (CLIs, the benchmark harness, the gateway)
builds its components through ``Runtime.from_settings`` so they share the
same router, meter, catalogue and event bus.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from justenough.core.config import Settings, load_settings
from justenough.core.events import EventBus, get_bus
from justenough.core.policy import PolicyRegistry
from justenough.core.pricing import PricingTable
from justenough.executor.meter import Meter
from justenough.executor.runner import GraphRunner
from justenough.nodes.base import Node
from justenough.nodes.cache import SemanticCache
from justenough.nodes.catalogue import build_catalogue
from justenough.planner.compiler import Compiler
from justenough.providers.registry import ModelRouter
from justenough.storage.db import TraceStore


@dataclass
class Runtime:
    settings: Settings
    policies: PolicyRegistry
    pricing: PricingTable
    bus: EventBus
    meter: Meter
    router: ModelRouter
    cache: SemanticCache
    catalogue: dict[str, Node]
    compiler: Compiler
    runner: GraphRunner
    store: TraceStore

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Runtime:
        s = settings or load_settings()
        pricing = PricingTable.from_file(s.resolve_path(s.pricing_file))
        bus = get_bus()
        meter = Meter(pricing, bus)
        router = ModelRouter.from_settings(s)
        cache = SemanticCache()
        catalogue = build_catalogue(router, cache)
        return cls(
            settings=s,
            policies=s.policies(),
            pricing=pricing,
            bus=bus,
            meter=meter,
            router=router,
            cache=cache,
            catalogue=catalogue,
            compiler=Compiler({k: n.spec for k, n in catalogue.items()}),
            runner=GraphRunner(catalogue, meter, bus),
            store=TraceStore(s.database_url),
        )

    async def start(self, warm: bool = True) -> None:
        await self.store.init()
        if warm:
            await asyncio.to_thread(self.warm)

    def warm(self) -> None:
        """Load local models (embedder, KB indexes, NLI) so the first request is not a cold start."""
        from justenough.nodes.claims import get_nli
        from justenough.nodes.rag import KB_ROOT, get_index

        for kb in sorted(p.name for p in KB_ROOT.iterdir() if p.is_dir()):
            get_index(kb)
        get_nli()

    async def close(self) -> None:
        await self.router.aclose()
        await self.store.close()
