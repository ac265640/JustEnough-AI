"""Run one request through a chosen graph template and print the trace tree.

Examples::

    python -m justenough.cli.run --template T8 --kb support "Can I return a damaged blender after 40 days?"
    python -m justenough.cli.run --template T11 --kb support \\
        "What is the restocking fee on a 32,000 rupee washing machine, and what is 18% GST on 4500?"
    python -m justenough.cli.run --template T7 --fault gemini:fail "Why is the sky blue?"   # outage drill
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from justenough.core.logging import configure_logging
from justenough.core.types import ImagePart, Request, Trace
from justenough.executor.circuit import Fault
from justenough.executor.runner import GraphResult
from justenough.runtime import Runtime


def render(res: GraphResult, trace: Trace) -> str:
    plan = res.plan
    lines = [f"trace {trace.trace_id}  template {plan.template_id} ({plan.arm})  status {res.status}",
             f"estimate: {plan.est_latency_ms:.0f} ms p50 / {plan.est_latency_p95_ms:.0f} ms p95, ${plan.est_cost_usd:.6f}"]
    for w in plan.why:
        lines.append(f"  why: {w}")
    t_start = min((r.started_at for r in trace.node_results), default=0.0)
    for i, layer in enumerate(plan.layers):
        lines.append(f"layer {i}{'  (parallel)' if len(layer) > 1 else ''}")
        for nid in layer:
            for r in [r for r in trace.node_results if r.node_id == nid or r.node_id.startswith(nid + "~")]:
                sig = ", ".join(f"{k}={v:.2f}" for k, v in list(r.signals.items())[:4])
                lines.append(
                    f"  ├─ {r.node_id:<18} {r.status.value:<11} +{(r.started_at - t_start) * 1000:6.0f} ms "
                    f"{r.ms:7.0f} ms  ${r.cost_usd:.6f}  {r.model or ''} {('[' + sig + ']') if sig else ''}"
                )
                if r.error:
                    lines.append(f"  │    error: {r.error[:140]}")
    for h in res.heals:
        lines.append(f"  healed: {h.node_id}: {h.failed} -> {h.replacement} ({'recovered' if h.recovered else 'not recovered'}); "
                     f"kept upstream {h.kept_upstream}; reason: {h.reason[:100]}")
    lines.append(f"total: {res.wall_ms:.0f} ms, ${res.cost_usd:.6f} real, ${trace.total_shadow_cost_usd:.6f} shadow")
    lines.append(f"\nanswer:\n{res.answer}")
    return "\n".join(lines)


async def main_async(a: argparse.Namespace) -> int:
    rt = Runtime.from_settings()
    configure_logging("WARNING", json=False)
    await rt.start()
    if a.fault:
        prov, mode = a.fault.split(":")
        rt.router.inject_fault(prov, Fault(mode))
    images = [ImagePart(Path(p).read_bytes(), "image/" + Path(p).suffix.lstrip(".").replace("jpg", "jpeg")) for p in a.image]
    req = Request(text=a.question, images=images, preset=a.preset)
    policy = rt.policies.get(a.policy)
    trace = Trace(trace_id=req.trace_id, request=req)
    plan = rt.compiler.compile(a.template, req, policy, a.modifier)
    if a.kb:
        for pn in plan.nodes.values():
            if pn.node == "rag_hybrid":
                pn.params["kb"] = a.kb
    res = await rt.runner.run(plan, req, trace, policy)
    trace.answer = res.answer
    trace.termination_reason = res.status
    await rt.store.write_request(req, policy.model_dump(mode="json"))
    await rt.store.write_node_runs(trace.trace_id, trace.node_results)
    await rt.store.write_trace(trace)
    print(render(res, trace))
    if a.json:
        print(json.dumps({"plan": plan.describe(), "heals": [h.as_dict() for h in res.heals],
                          "circuits": rt.router.circuit_states()}, indent=2))
    await rt.close()
    return 0 if res.status == "ok" else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--template", default="T4")
    ap.add_argument("--modifier", action="append", default=[], help="+verify, +claims, +think")
    ap.add_argument("--policy", default="balanced")
    ap.add_argument("--preset", default="customer_support", help="domain preset (selects the KB)")
    ap.add_argument("--kb", help="override the knowledge base")
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--fault", help="provider:mode, e.g. gemini:fail or gemini:slow")
    ap.add_argument("--json", action="store_true")
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
