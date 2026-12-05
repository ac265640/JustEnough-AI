"""Oracle labelling: run every feasible template on every train and cal item.

Produces ``data/oracle/oracle_{split}.parquet`` with one row per
(item, template): success, real cost, shadow cost, replayed latency, status
and all node signals. This counterfactual table trains the need estimator
and success heads (Phase 5), the planner's predictions (Phase 6), confidence
fusion (Phase 7), the end-to-end gate replay (Phase 8) and the bandit warm
start (Phase 9). Rows are never dropped: provider failures after retries are
kept with ``status = provider_error``.

Feasibility: retrieval templates (T4, T8, T11) need a knowledge base, which
in production comes from the caller's preset; items without one skip them.
Labelling runs without role failover or node healing so each label reflects
its template alone.

Usage: ``python -m bench.run_oracle [--splits train cal] [--limit N]``
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections import Counter
from collections.abc import Awaitable

from bench.harness import Harness, RunRow, load_split, write_rows
from justenough.core.config import REPO_ROOT
from justenough.core.logging import configure_logging
from justenough.runtime import Runtime

ALWAYS = ["T1", "T1d", "T1db", "T2", "T3", "T5", "T7"]
WITH_KB = ["T4", "T8", "T11"]
OUT = REPO_ROOT / "data" / "oracle"


def templates_for(item: dict, only: list[str] | None = None) -> list[str]:
    ts = ALWAYS + (WITH_KB if item.get("kb") else [])
    return [t for t in ts if not only or t in only]


class _Progress:
    def __init__(self, split: str, total: int, h: Harness) -> None:
        self.split, self.total, self.h, self.done, self.t0 = split, total, h, 0, time.time()

    async def track(self, coro: Awaitable[RunRow]) -> RunRow:
        r = await coro
        self.done += 1
        if self.done % 100 == 0 or self.done == self.total:
            el = (time.time() - self.t0) / 60
            cache = self.h.rt.router.response_cache
            print(f"[{self.split}] {self.done}/{self.total} runs  {el:.1f} min  cache hits {cache.hits}",
                  file=sys.stderr, flush=True)
        return r


async def label(splits: list[str], limit: int | None, concurrency: int, only: list[str] | None = None,
                cache_only: bool = False) -> None:
    rt = Runtime.from_settings()
    configure_logging("ERROR", json=False)
    await rt.start()
    h = Harness(rt, labelling=True, concurrency=concurrency)
    rt.router.cache_only = cache_only
    for split in splits:
        items = load_split(split)[:limit] if limit else load_split(split)
        jobs = [(it, t) for it in items for t in templates_for(it, only)]
        progress = _Progress(split, len(jobs), h)
        rows = await asyncio.gather(*(progress.track(h.run_template(it, split, t)) for it, t in jobs))
        suffix = "" if not only else "_" + "-".join(only)
        write_rows(list(rows), OUT / f"oracle_{split}{suffix}.parquet")
        st = Counter(r.status for r in rows)
        spend = sum(r.cost_usd for r in rows)
        print(f"{split}: {len(rows)} rows, statuses {dict(st)}, equivalent cost this pass ${spend:.4f}")
    await rt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["train", "cal"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--templates", nargs="*", help="label only these templates (partial table)")
    ap.add_argument("--cache-only", action="store_true",
                    help="snapshot: build the table from recorded responses only; unrecorded runs are marked not_labelled")
    a = ap.parse_args()
    asyncio.run(label(a.splits, a.limit, a.concurrency, a.templates, a.cache_only))


if __name__ == "__main__":
    main()
