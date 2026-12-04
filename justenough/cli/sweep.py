"""Run every template once on a representative live input; print a summary table.

Used as the Phase 3 exit check: every template runs end to end on real
models, and a forced cloud outage still completes through healing.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from justenough.core.config import REPO_ROOT
from justenough.core.logging import configure_logging
from justenough.core.types import ImagePart, Request, Trace
from justenough.executor.circuit import Fault
from justenough.runtime import Runtime

INVOICE = REPO_ROOT / "data" / "samples" / "invoice_blender.png"

CASES = [
    ("T1", "balanced", "What is 18.5% of 43,250 plus GST at 18%?", None, False),
    ("T1d", "balanced", "How many days between 2026-01-15 and 2026-03-01?", None, False),
    ("T1db", "balanced", "What is the status of order ORD-50007?", None, False),
    ("T2", "balanced", "Suggest a name for a golden retriever puppy.", None, False),
    ("T2h", "balanced", "How long is the standard return window?", "support", False),
    ("T3", "balanced", "Explain compound interest in two sentences.", None, False),
    ("T4", "balanced", "Can I return a damaged blender after 40 days?", "support", False),
    ("T5", "balanced", "If 3 machines make 3 widgets in 3 minutes, how long do 100 machines take for 100 widgets?", None, False),
    ("T6", "balanced", "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. What does the ball cost?", None, False),
    ("T7", "strict", "What are the trade-offs between a 3-year FD and a savings account for an emergency fund?", None, False),
    ("T8", "strict", "Is it safe to take ibuprofen with warfarin?", "health", False),
    ("T11", "strict", "What is the restocking fee on a 32,000 rupee washing machine, and what is 18% GST on 4500?", "support", False),
    ("T4", "balanced", "What was the total on this invoice and can I still return the item?", "support", True),
    ("T7", "balanced", "Why is the sky blue? One sentence. [outage drill: Gemini down]", None, False),
]


async def main_async() -> int:
    rt = Runtime.from_settings()
    configure_logging("ERROR", json=False)
    await rt.start()
    rows = []
    for i, (tid, pol_name, q, kb, image) in enumerate(CASES):
        outage = "outage drill" in q
        rt.router.inject_fault("gemini", Fault("fail") if outage else None)
        imgs = [ImagePart(INVOICE.read_bytes(), "image/png")] if image else []
        req = Request(text=q.split(" [")[0], images=imgs, preset="customer_support")
        trace = Trace(trace_id=req.trace_id, request=req)
        policy = rt.policies.get(pol_name)
        plan = rt.compiler.compile(tid, req, policy)
        for pn in plan.nodes.values():
            if pn.node == "rag_hybrid" and kb:
                pn.params["kb"] = kb
        res = await rt.runner.run(plan, req, trace, policy)
        trace.answer, trace.termination_reason = res.answer, res.status
        await rt.store.write_request(req, policy.model_dump(mode="json"))
        await rt.store.write_node_runs(trace.trace_id, trace.node_results)
        await rt.store.write_trace(trace)
        failovers = sum(1 for r in trace.node_results if r.signals.get("failed_over"))
        rows.append((tid + ("+img" if image else ""), pol_name, res.status, res.wall_ms, res.cost_usd,
                     len(res.heals), failovers, (res.answer or "").replace("\n", " ")[:70]))
        print(f"[{i + 1}/{len(CASES)}] {tid} {res.status}", file=sys.stderr)
    rt.router.inject_fault("gemini", None)
    print(f"\n{'template':<9}{'policy':<10}{'status':<10}{'ms':>8}{'cost $':>11}{'heals':>7}{'fo':>4}  answer")
    for r in rows:
        print(f"{r[0]:<9}{r[1]:<10}{r[2]:<10}{r[3]:>8.0f}{r[4]:>11.6f}{r[5]:>7}{r[6]:>4}  {r[7]}")
    await rt.close()
    ok = sum(r[2] in ("ok", "deadline") and bool(r[7]) for r in rows)
    print(f"\n{ok}/{len(rows)} templates produced an answer")
    return 0 if ok == len(rows) else 1


def main() -> None:
    sys.exit(asyncio.run(main_async()))


if __name__ == "__main__":
    main()
