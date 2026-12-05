"""Final benchmark (Phase 12): frozen test-split run through the real gateway.

1. **Live run.** Every test item is sent to the OpenAI-compatible gateway
   (in-process ASGI, same code path as production) as ``model=justenough``
   under the balanced policy. Answers are graded deterministically; real
   cost and latency come from the gateway's own ``x_justenough`` record.
   Model responses go through the persistent response cache, so a rerun is
   exact and free; the first run is live.
2. **Baselines** are read from ``runs/baselines/`` (``make baselines``),
   which served them through the same runtime.
3. **Ablations** replay the controller on the test split's oracle rows
   (``python -m bench.run_oracle --splits test``), which record what each
   template did on each item. Labels of the test split are used only here,
   for evaluation, never for training, calibration or thresholds.
4. 95% confidence intervals by bootstrap over items (2,000 resamples).

Writes ``runs/bench/final.json`` / ``final.md`` and the per-item parquet.
Usage: ``python -m bench.run_bench [--limit N] [--skip-live]``
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bench.graders import grade
from bench.harness import RUNS, load_split
from justenough.core.config import REPO_ROOT
from justenough.providers.response_cache import ResponseCache

OUT = RUNS / "bench"
DOMAIN = {"support": "customer_support", "health": "clinical", "fintech": "fintech", "wiki": "general_kb"}


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


async def live_run(items: list[dict[str, Any]], concurrency: int) -> pd.DataFrame:
    import httpx

    from justenough.engine import Engine
    from justenough.gateway.app import create_app

    engine = await Engine.create()
    engine.rt.router.response_cache = ResponseCache(RUNS / "response_cache.db")
    engine.learner.enabled = False  # frozen: no learning from test traffic
    engine.cache_enabled = False  # every measured request runs its route; no answer reuse across items
    app = create_app(engine)
    sem = asyncio.Semaphore(concurrency)
    rows: list[dict[str, Any]] = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://je", timeout=600) as client:

        async def one(it: dict[str, Any]) -> None:
            content: Any = it["input"]["text"]
            if img := it["input"].get("image"):
                b64 = base64.b64encode((REPO_ROOT / img).read_bytes()).decode()
                content = [{"type": "text", "text": it["input"]["text"]}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
            body = {"model": "justenough", "messages": [{"role": "user", "content": content}],
                    "x_justenough": {"policy": "balanced", **({"domain": DOMAIN[it["kb"]]} if it.get("kb") else {})}}
            async with sem:
                r = await client.post("/v1/chat/completions", json=body)
            if r.status_code != 200:
                rows.append({"item_id": it["id"], "slice": it["slice"], "success": False, "error": r.text[:300], "cost_usd": 0.0,
                             "latency_ms": 0.0, "route": None, "accepted": False, "abstained": False})
                return
            j = r.json()
            x = j["x_justenough"]
            ans = j["choices"][0]["message"]["content"]
            rows.append({"item_id": it["id"], "slice": it["slice"], "success": (not x["abstained"]) and grade(it, ans), "answer": ans,
                         "cost_usd": x["cost_usd"], "shadow_cost_usd": x.get("shadow_cost_usd", 0.0),
                         # Replayed latency, like the baselines: each node's recorded duration (a cache hit keeps the
                         # original call's time). Summed over every node that ran, so parallel branches count twice:
                         # an upper bound on the critical path, never flattering. Wall time is kept separately.
                         "latency_ms": sum(float(n.get("ms") or 0.0) for n in x.get("nodes") or []) or x["latency_ms"],
                         "wall_ms": x["latency_ms"],
                         "route": x["route"], "accepted": x["accepted"], "abstained": x["abstained"], "p_correct": x["p_correct"],
                         "replans": len(x["replans"]), "error": None})

        await asyncio.gather(*(one(it) for it in items))
    await engine.close()
    return pd.DataFrame(rows)


def system_row(name: str, df: pd.DataFrame) -> dict[str, Any]:
    s = df["success"].astype(float).to_numpy()
    lat = df["latency_ms"].to_numpy() / 1000
    return {"system": name, "n": len(df), "success": float(s.mean()), "success_ci": bootstrap_ci(s),
            "cost_per_1k": 1000 * float(df["cost_usd"].mean()), "lat_mean_s": float(lat.mean()), "lat_p95_s": float(np.percentile(lat, 95))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--skip-live", action="store_true")
    a = ap.parse_args()
    from justenough.core.logging import configure_logging

    configure_logging("ERROR", json=False)
    test = load_split("test")[: a.limit] if a.limit else load_split("test")
    OUT.mkdir(parents=True, exist_ok=True)
    live_path = OUT / "justenough_test.parquet"
    if not a.skip_live:
        df = asyncio.run(live_run(test, a.concurrency))
        df.to_parquet(live_path, index=False)
    df = pd.read_parquet(live_path)

    rows = [system_row("JustEnough (balanced)", df)]
    for p in sorted(Path(RUNS / "baselines").glob("*.parquet")):
        b = pd.read_parquet(p)
        b = b[b["item_id"].isin(df["item_id"])]
        if len(b):
            rows.append(system_row(p.stem, b))
    slices: dict[str, dict[str, float]] = {}
    for r in rows:
        src = df if r["system"].startswith("JustEnough") else pd.read_parquet(RUNS / "baselines" / f"{r['system']}.parquet")
        for sl, g in src[src["item_id"].isin(df["item_id"])].groupby("slice"):
            slices.setdefault(str(sl), {})[r["system"]] = float(g["success"].mean())
    extra = {"accepted_share": float(df["accepted"].mean()), "abstained_share": float(df["abstained"].mean()),
             "error_among_accepted": float(1 - df[df["accepted"]]["success"].mean()) if df["accepted"].any() else None,
             "route_mix": df["route"].value_counts().to_dict(), "mean_replans": float(df["replans"].mean()),
             "provider_or_http_errors": int(df["error"].notna().sum())}
    ablations_path = OUT / "ablations.json"
    ablations = json.loads(ablations_path.read_text()) if ablations_path.exists() else None
    out = {"rows": rows, "slices": slices, "justenough": extra, "ablations": ablations}
    (OUT / "final.json").write_text(json.dumps(out, indent=2, default=float))
    md = ["| System | n | Success (95% CI) | Cost per 1k ($) | Mean latency (s) | p95 latency (s) |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r['system']} | {r['n']} | {r['success']:.1%} ({r['success_ci'][0]:.1%} to {r['success_ci'][1]:.1%}) | {r['cost_per_1k']:.4f} | "
           f"{r['lat_mean_s']:.2f} | {r['lat_p95_s']:.2f} |" for r in rows]
    md += ["", f"JustEnough: accepted {extra['accepted_share']:.1%}, abstained {extra['abstained_share']:.1%}, error among accepted "
           f"{extra['error_among_accepted']}, mean repairs {extra['mean_replans']:.2f}, errors {extra['provider_or_http_errors']}",
           f"Route mix: {extra['route_mix']}"]
    (OUT / "final.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
