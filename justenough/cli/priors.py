"""Measure node latency and cost priors and write ``configs/catalogue.yaml``.

Each node runs ``--n`` times (default 20) on representative inputs through
the real meter. Model calls hit the real providers, so this costs a few
cents of Gemini usage. Local model calls are warmed once before timing.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import statistics
import sys
from typing import Any

import yaml

from justenough.core.config import load_settings
from justenough.core.logging import configure_logging
from justenough.core.pricing import PricingTable
from justenough.executor.meter import Meter
from justenough.nodes.base import NodeContext
from justenough.nodes.catalogue import CATALOGUE_FILE, build_catalogue
from justenough.nodes.rag import get_index
from justenough.providers.registry import ModelRouter

CASES: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "calc": [("What is 18.5% of 43,250 plus GST at 18%?", {}), ("(1250 * 12) / 7", {})],
    "datetime_units": [("How many days between 2026-01-15 and 2026-03-01?", {}), ("convert 5 miles to km", {})],
    "mock_db": [("Where is my order ORD-50007?", {}), ("show me kettles", {})],
    "rag_hybrid": [("Can I return a damaged blender after 40 days?", {"params": {"kb": "support"}}),
                   ("Is ibuprofen safe with warfarin?", {"params": {"kb": "health"}})],
    "llm_S": [("What is the capital of Japan?", {})],
    "llm_M_local": [("Name three primary colours.", {})],
    "llm_M": [("Explain in two sentences why the sky is blue.", {})],
    "llm_L": [("A train leaves at 9:40 and arrives at 13:05. How long is the trip?", {})],
    "verifier": [("What is 12 * 12?", {"inputs": {"draft": "144"}})],
    "claim_check": [("Can I return a damaged blender after 40 days?", {"inputs": {"draft": "Yes. Damaged items can be reported within 60 days of delivery. Return shipping is free."}, "rag": "support"})],
    "cache": [("What is the return window?", {})],
}
COSTLY = {"llm_M", "llm_L", "verifier"}


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


async def main_async(n: int, n_cloud: int, only: list[str]) -> int:
    settings = load_settings()
    configure_logging("WARNING", json=False)
    meter = Meter(PricingTable.from_file(settings.resolve_path(settings.pricing_file)))
    router = ModelRouter.from_settings(settings)
    nodes = build_catalogue(router)
    out: dict[str, dict[str, Any]] = {}
    for name, cases in CASES.items():
        if only and name not in only:
            continue
        node = nodes[name]
        reps = n_cloud if name in COSTLY else n
        ms, cost, shadow, fails = [], [], [], 0
        for i in range(reps + 1):  # first run is warm-up, discarded
            text, extra = cases[i % len(cases)]
            ctx = NodeContext.standalone(text, meter, inputs=dict(extra.get("inputs", {})), params=dict(extra.get("params", {})))
            if kb := extra.get("rag"):
                ctx.inputs["evidence"] = get_index(kb).search(text)
            res = await node.run(ctx)
            if i == 0:
                continue
            if not res.ok:
                fails += 1
                continue
            ms.append(res.ms)
            cost.append(res.cost_usd)
            shadow.append(res.shadow_cost_usd)
        if not ms:
            print(f"{name:<14} all {reps} runs failed", file=sys.stderr)
            continue
        out[name] = {
            "p50_ms": round(statistics.median(ms), 1),
            "p95_ms": round(pct(ms, 0.95), 1),
            "mean_cost_usd": round(statistics.fmean(cost), 8),
            "mean_shadow_cost_usd": round(statistics.fmean(shadow), 8),
            "runs": len(ms),
            "failures": fails,
        }
        print(f"{name:<14} p50 {out[name]['p50_ms']:>8.1f} ms  p95 {out[name]['p95_ms']:>8.1f} ms  "
              f"cost ${out[name]['mean_cost_usd']:.6f}  shadow ${out[name]['mean_shadow_cost_usd']:.6f}  "
              f"runs {len(ms)} fail {fails}")
    await router.aclose()
    existing: dict[str, Any] = {}
    if CATALOGUE_FILE.exists():
        existing = yaml.safe_load(CATALOGUE_FILE.read_text()) or {}
    nodes_out = {**existing.get("nodes", {}), **out}
    doc = {
        "measured_on": dt.date.today().isoformat(),
        "machine": "Apple M4 MacBook Air, 16 GB (fanless), on AC power",
        "method": "python -m justenough.cli.priors; first run per node discarded as warm-up",
        "nodes": nodes_out,
    }
    CATALOGUE_FILE.write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"wrote {CATALOGUE_FILE}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20, help="runs per local node")
    ap.add_argument("--n-cloud", type=int, default=8, help="runs per paid cloud node")
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    sys.exit(asyncio.run(main_async(a.n, a.n_cloud, a.only)))


if __name__ == "__main__":
    main()
