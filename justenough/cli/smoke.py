"""``make smoke``: call every configured model role and print a metered table.

Each role is called twice: the first call may include a cold load (local
models) and the second is warm, so cold and warm latency are reported
separately. Every call goes through the same ``Meter`` the engine uses and is
written to ``node_runs`` in the trace store.

Exit code is non-zero if any configured role fails.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from justenough.core.config import load_settings
from justenough.core.events import EventBus
from justenough.core.logging import configure_logging, get_logger
from justenough.core.pricing import PricingTable
from justenough.core.types import Msg, NodeResult, Request, Trace
from justenough.executor.meter import Meter
from justenough.providers.registry import ModelRouter
from justenough.storage.db import TraceStore

log = get_logger("smoke")

PROMPT = "Reply with exactly one short sentence: what is the capital of France?"


async def _call(router: ModelRouter, meter: Meter, trace: Trace, role: str, tag: str) -> NodeResult:
    r = router.role(role)
    try:
        async with meter.node(trace, f"{role}:{tag}", "llm", provider=r.provider.name, model=r.model, local=r.local) as m:
            served, gen = await router.call_with_failover(role, [Msg("user", PROMPT)], max_tokens=256)
            m.local = router.role(served).local
            m.record_gen(gen)
            if served != role:
                m.result.node_id = f"{role}->{served}:{tag}"
    except Exception as exc:  # reported in the table, not raised
        log.error("smoke_role_failed", role=role, error=str(exc))
    return trace.node_results[-1]


async def run(roles: list[str] | None) -> int:
    settings = load_settings()
    configure_logging(settings.log_level, json=False)
    pricing = PricingTable.from_file(settings.resolve_path(settings.pricing_file))
    meter = Meter(pricing, EventBus())
    router = ModelRouter.from_settings(settings)
    store = TraceStore(settings.database_url)
    await store.init()

    available = settings.configured_roles()
    targets = roles or list(settings.roles)
    trace = Trace(trace_id=Request(text="smoke").trace_id, request=Request(text=PROMPT, preset="smoke"))
    rows: list[tuple[str, NodeResult, NodeResult | None]] = []
    for role in targets:
        if role not in available:
            print(f"skip {role}: provider not configured (missing API key?)", file=sys.stderr)
            continue
        first = await _call(router, meter, trace, role, "first")
        second = await _call(router, meter, trace, role, "warm") if first.ok else None
        rows.append((role, first, second))

    await store.write_node_runs(trace.trace_id, trace.node_results)
    await router.aclose()
    await store.close()

    hdr = f"{'role':<15}{'model':<28}{'status':<8}{'first ms':>10}{'cold':>6}{'warm ms':>10}{'tok in/out':>12}{'cost $':>12}{'shadow $':>12}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    failed = 0
    for role, a, b in rows:
        ref = b or a
        failed += 0 if (a.ok and (b is None or b.ok)) else 1
        print(
            f"{role:<15}{(a.model or '?')[:27]:<28}{ref.status.value:<8}{a.ms:>10.0f}"
            f"{'yes' if a.cold_start else 'no':>6}{(b.ms if b else float('nan')):>10.0f}"
            f"{f'{ref.tokens_in}/{ref.tokens_out}':>12}{ref.cost_usd:>12.7f}{ref.shadow_cost_usd:>12.7f}"
        )
        if not ref.ok:
            print(f"         error: {ref.error}")
    print(f"\ntrace {trace.trace_id}: {len(trace.node_results)} node_runs rows written")
    return 1 if failed or not rows else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roles", nargs="*", help="roles to test (default: all)")
    sys.exit(asyncio.run(run(ap.parse_args().roles)))


if __name__ == "__main__":
    main()
