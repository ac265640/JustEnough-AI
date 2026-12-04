"""Baselines on the held-out test split.

Every baseline runs on the same deployed runtime as JustEnough (role
failover and node healing on, response cache on) so the comparison is
like for like. Baselines never see labels or the oracle table.

=================  =========================================================
Fixed-S            always T2 (small local model)
Fixed-M            always T3 (mid-tier cloud model)
Fixed-L            always T7 (large cloud model)
Fixed-Max          T8 (retrieve + L + verifier + claim check) when a KB is
                   available, else T7 + verifier: the "always maximum" stack
Fixed-Max-Local    T3 under ``privacy=local_only`` (rewritten to the local
                   medium model); vision items are infeasible and count as
                   failures
Heuristic          a hand-written keyword router (no learning): tools for
                   arithmetic / dates / record lookups, T4 with a KB, T2 for
                   short questions, T3 otherwise
=================  =========================================================

Output: ``runs/baselines/{system}.parquet`` plus a markdown summary table
``runs/baselines/summary.md`` (success, mean and p95 cost, mean and p95
replayed latency).

Usage: ``python -m bench.run_baselines [--systems Fixed-S Fixed-M] [--limit N]``
"""

from __future__ import annotations

import argparse
import asyncio
import re
from typing import Any

from bench.harness import BENCH_POLICY, RUNS, Harness, RunRow, load_split, write_rows
from justenough.core.logging import configure_logging
from justenough.core.types import PrivacyLevel
from justenough.runtime import Runtime

OUT = RUNS / "baselines"
LOCAL_POLICY = BENCH_POLICY.model_copy(update={"name": "bench_local", "privacy": PrivacyLevel.LOCAL_ONLY})

_ARITH = re.compile(r"\d\s*[-+*/x\u00d7^%]\s*\d|\b(?:percent|gst|interest|emi|sum of|product of|sqrt|square root)\b", re.I)
_DATES = re.compile(r"\b(?:days? (?:between|until|after|before)|weekday|convert|timezone|time zone|in (?:km|miles|kg|lb|celsius|fahrenheit))\b", re.I)
_RECORD = re.compile(r"\b(?:order|customer|account|ticket|invoice)\s*(?:#|no\.?|id)?\s*[A-Z]{1,4}-?\d{3,}", re.I)


def heuristic_template(item: dict[str, Any]) -> str:
    text = item["input"]["text"]
    if _RECORD.search(text):
        return "T1db"
    if _DATES.search(text):
        return "T1d"
    if _ARITH.search(text) and not item["input"].get("image"):
        return "T1"
    if item.get("kb"):
        return "T4"
    return "T2" if len(text) < 80 and not item["input"].get("image") else "T3"


def plan_for(system: str, item: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    match system:
        case "Fixed-S":
            return "T2", ()
        case "Fixed-M" | "Fixed-Max-Local":
            return "T3", ()
        case "Fixed-L":
            return "T7", ()
        case "Fixed-Max":
            return ("T8", ()) if item.get("kb") else ("T7", ("+verify",))
        case "Heuristic":
            return heuristic_template(item), ()
    raise ValueError(system)


SYSTEMS = ["Fixed-S", "Fixed-M", "Fixed-L", "Fixed-Max", "Fixed-Max-Local", "Heuristic"]


def summarise(rows: list[RunRow]) -> dict[str, float]:
    import numpy as np

    cost = np.array([r.cost_usd for r in rows])
    lat = np.array([r.latency_ms for r in rows])
    return {
        "n": len(rows),
        "success": float(np.mean([r.success for r in rows])),
        "cost_mean": float(cost.mean()),
        "cost_p95": float(np.percentile(cost, 95)),
        "lat_mean_ms": float(lat.mean()),
        "lat_p95_ms": float(np.percentile(lat, 95)),
        "provider_errors": sum(r.status == "provider_error" for r in rows),
    }


def table(results: dict[str, dict[str, float]]) -> str:
    out = ["| System | n | Success | Mean cost ($) | p95 cost ($) | Mean latency (s) | p95 latency (s) | Provider errors |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in results.items():
        out.append(f"| {name} | {s['n']} | {s['success']:.1%} | {s['cost_mean']:.6f} | {s['cost_p95']:.6f} | "
                   f"{s['lat_mean_ms'] / 1000:.2f} | {s['lat_p95_ms'] / 1000:.2f} | {s['provider_errors']} |")
    return "\n".join(out)


async def run(systems: list[str], limit: int | None, concurrency: int, split: str) -> None:
    rt = Runtime.from_settings()
    configure_logging("ERROR", json=False)
    await rt.start()
    h = Harness(rt, labelling=False, concurrency=concurrency)
    items = load_split(split)[:limit] if limit else load_split(split)
    results: dict[str, dict[str, float]] = {}
    for system in systems:
        policy = LOCAL_POLICY if system == "Fixed-Max-Local" else BENCH_POLICY
        jobs = [(it, *plan_for(system, it)) for it in items]
        rows = list(await asyncio.gather(*(h.run_template(it, split, t, system=system, policy=policy, modifiers=mods)
                                           for it, t, mods in jobs)))
        write_rows(rows, OUT / f"{system}.parquet")
        results[system] = summarise(rows)
        print(system, {k: round(v, 5) for k, v in results[system].items()}, flush=True)
    md = table(results)
    (OUT / "summary.md").write_text(md + "\n")
    print(md)
    await rt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=6)
    a = ap.parse_args()
    asyncio.run(run(a.systems, a.limit, a.concurrency, a.split))


if __name__ == "__main__":
    main()
