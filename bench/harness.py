"""Benchmark harness: run items through templates on the real runtime.

* Every model call goes through the persistent response cache
  (``runs/response_cache.db``), so a rerun replays stored responses with
  their original tokens, cost and latency, and costs nothing.
* Latency is the **replayed critical path** of the plan: per-node measured
  durations combined along the DAG. It equals wall-clock time for a live run
  and stays meaningful for cached reruns.
* Labelling mode (``labelling=True``) disables role failover and node
  healing, so a template's label reflects that template alone. Provider
  errors are retried (up to 3 attempts with backoff); a still-failing run is
  stored as an explicit error row rather than silently dropped.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.graders import grade
from justenough.core.config import REPO_ROOT
from justenough.core.policy import InferencePolicy
from justenough.core.types import ImagePart, NodeStatus, Request, Trace
from justenough.executor.runner import GraphResult
from justenough.planner.compiler import CompiledPlan
from justenough.providers.response_cache import ResponseCache
from justenough.runtime import Runtime

SPLITS = REPO_ROOT / "data" / "splits"
RUNS = REPO_ROOT / "runs"
KB_PRESET = {"support": "customer_support", "health": "clinical", "fintech": "fintech", "wiki": "general_kb", None: "general"}
BENCH_POLICY = InferencePolicy(name="bench", alpha=0.1, max_cost_usd=1.0, max_latency_ms=180_000, lambda_cost=0.0, lambda_latency=0.0)
PROVIDER_ERRORS = ("ProviderError", "ProviderUnavailable", "ProviderTimeout", "circuit open", "HTTP 5", "HTTP 429", "timed out")


def load_split(name: str) -> list[dict[str, Any]]:
    """Items of a split. ``JE_TEST_SUBSET=N`` evaluates on a stratified N-item subset of test.

    The subset keeps each slice's share of the split (largest remainders),
    is chosen with a fixed seed, and is reported wherever results are.
    """
    items = [json.loads(line) for line in (SPLITS / f"{name}.jsonl").read_text().splitlines() if line.strip()]
    n = int(os.environ.get("JE_TEST_SUBSET", "0") or 0)
    if name == "test" and 0 < n < len(items):
        items = stratified_subset(items, n)
    return items


def stratified_subset(items: list[dict[str, Any]], n: int, seed: int = 2026) -> list[dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by.setdefault(it["slice"], []).append(it)
    quota = {k: n * len(v) / len(items) for k, v in by.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: n - sum(take.values())]:
        take[k] += 1
    rng = random.Random(seed)
    keep = {it["id"] for k, v in by.items() for it in rng.sample(v, take[k])}
    return [it for it in items if it["id"] in keep]


def to_request(item: dict[str, Any]) -> Request:
    images = []
    if path := item["input"].get("image"):
        images.append(ImagePart((REPO_ROOT / path).read_bytes(), "image/png"))
    return Request(text=item["input"]["text"], images=images, preset=KB_PRESET.get(item.get("kb"), "general"),
                   caller_id="bench")


def critical_path_ms(plan: CompiledPlan, trace: Trace) -> float:
    dur: dict[str, float] = {}
    for r in trace.node_results:
        base = r.node_id.split("~")[0]
        dur[base] = dur.get(base, 0.0) + r.ms
    finish: dict[str, float] = {}
    for layer in plan.layers:
        for nid in layer:
            start = max((finish[e.src] for e in plan.parents(nid) if e.src in finish), default=0.0)
            finish[nid] = start + dur.get(nid, 0.0)
    return max(finish.values(), default=0.0)


@dataclass(slots=True)
class RunRow:
    item_id: str
    slice: str
    split: str
    system: str
    template: str
    success: bool
    answer: str | None
    cost_usd: float
    shadow_cost_usd: float
    latency_ms: float
    status: str
    error: str | None
    heals: int
    failovers: int
    attempts: int
    signals: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__}  # type: ignore[attr-defined]


def _provider_failure(trace: Trace, res: GraphResult) -> str | None:
    for r in trace.node_results:
        if r.status in (NodeStatus.ERROR, NodeStatus.TIMEOUT) and r.error and any(p in r.error for p in PROVIDER_ERRORS):
            return r.error
    return None


class Harness:
    def __init__(self, rt: Runtime, labelling: bool = True, concurrency: int = 6) -> None:
        self.rt = rt
        rt.router.response_cache = ResponseCache(RUNS / "response_cache.db")
        rt.router.failover = not labelling
        rt.runner.heal = not labelling
        self.sem = asyncio.Semaphore(concurrency)

    async def run_template(self, item: dict[str, Any], split: str, template: str, *, system: str | None = None,
                           policy: InferencePolicy = BENCH_POLICY, modifiers: Iterable[str] = ()) -> RunRow:
        async with self.sem:
            attempts, err = 0, None
            while True:
                attempts += 1
                req = to_request(item)
                trace = Trace(trace_id=req.trace_id, request=req)
                try:
                    plan = self.rt.compiler.compile(template, req, policy, list(modifiers))
                except Exception as exc:
                    return RunRow(item["id"], item["slice"], split, system or template, template, False, None, 0, 0, 0,
                                  "infeasible", str(exc), 0, 0, attempts, {})
                for pn in plan.nodes.values():
                    if pn.node == "rag_hybrid" and item.get("kb"):
                        pn.params["kb"] = item["kb"]
                res = await self.rt.runner.run(plan, req, trace, policy)
                err = _provider_failure(trace, res)
                if err is None or attempts >= 3 or "cache-only" in err:
                    break
                await asyncio.sleep(2.0 * attempts + random.random())
            answer = res.answer
            ok = res.status != "failed" and grade(item, answer)
            return RunRow(
                item["id"], item["slice"], split, system or template, template, ok, answer, res.cost_usd,
                trace.total_shadow_cost_usd, critical_path_ms(plan, trace), res.status if err is None else ("not_labelled" if "cache-only" in err else "provider_error"),
                err, len(res.heals), sum(1 for r in trace.node_results if r.signals.get("failed_over")), attempts,
                {k: round(v, 5) for k, v in res.signals.items()},
            )


def write_rows(rows: list[RunRow], path: Path) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r.as_dict() for r in rows])
    df["signals"] = df["signals"].map(json.dumps)
    df.to_parquet(path, index=False)
