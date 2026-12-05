"""Offline simulation of the optimizer on the cal split (Phase 6 exit check).

Each cal item's oracle rows record what *every* labelled template actually
did on it (success, real cost, replayed latency). A routing policy is scored
by looking up the outcome of the template it picks, so policies are compared
on identical, real outcomes without new model calls.

Compared policies
* Fixed-S (T2), Fixed-M (T3), Fixed-M-think (T5), RAG-M (T4 with a KB, else T3)
* Heuristic: the keyword router from ``bench.run_baselines``
* JustEnough optimizer under the balanced policy, restricted to labelled routes
* Oracle: the cheapest successful template per item (an upper bound, not a policy)

Only items with a label for every compared template are scored, so every
policy is measured on the same set. The estimator was trained on train only.

Usage: ``python -m bench.simulate_optimizer [--policy balanced]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from bench.harness import RUNS, load_split, to_request
from bench.run_baselines import heuristic_template
from bench.train_estimator import ARTIFACT, load_oracle, view_of
from justenough.core.config import load_settings
from justenough.estimator.model import NeedEstimator
from justenough.nodes.embed import get_embedder
from justenough.planner.optimizer import Optimizer
from justenough.runtime import Runtime

Picker = Callable[[dict[str, Any]], str]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", default="balanced")
    a = ap.parse_args()

    cal = load_split("cal")
    df = load_oracle("cal")
    labelled = set(df["template"].unique())
    table = {(r.item_id, r.template): r for r in df.itertuples()}

    rt = Runtime.from_settings(load_settings())
    policy = rt.policies.resolve(a.policy, {}, {})
    est = NeedEstimator.load(ARTIFACT)
    opt = Optimizer(rt.compiler)
    vecs = get_embedder().encode([it["input"]["text"] for it in cal])

    chosen: dict[str, str] = {}
    planner_ms: list[float] = []
    for i, it in enumerate(cal):
        e = est.estimate(view_of(it), vecs[i], explain=False)
        d = opt.plan(to_request(it), e, policy, has_kb=bool(it.get("kb")), allowed=labelled)
        chosen[it["id"]] = d.chosen.template
        planner_ms.append(d.ms)

    policies: dict[str, Picker] = {
        "Fixed-S (T2)": lambda it: "T2",
        "Fixed-M (T3)": lambda it: "T3",
        "Fixed-M-think (T5)": lambda it: "T5",
        "RAG-M (T4 / T3)": lambda it: "T4" if it.get("kb") else "T3",
        "Fixed-L (T7)": lambda it: "T7",
        "Max: RAG-L + verify (T8 / T7)": lambda it: "T8" if it.get("kb") else "T7",
        "Heuristic router": heuristic_template,
        "JustEnough optimizer": lambda it: chosen[it["id"]],
    }
    needed = {t for it in cal for f in policies.values() for t in [f(it)]}
    scored = [it for it in cal if all((it["id"], f(it)) in table for f in policies.values())]

    def oracle_pick(it: dict[str, Any]) -> str:
        rows = [table[(it["id"], t)] for t in labelled if (it["id"], t) in table]
        ok = [r for r in rows if r.success]
        best = min(ok, key=lambda r: (r.cost_usd, r.latency_ms)) if ok else min(rows, key=lambda r: (r.cost_usd, r.latency_ms))
        return str(best.template)

    policies["Oracle (upper bound)"] = oracle_pick
    out = []
    for name, f in policies.items():
        rows = [table[(it["id"], f(it))] for it in scored]
        lat = np.array([r.latency_ms for r in rows])
        out.append({"policy": name, "n": len(rows), "success": float(np.mean([r.success for r in rows])),
                    "cost_per_1k": 1000 * float(np.mean([r.cost_usd for r in rows])),
                    "lat_mean_s": float(lat.mean()) / 1000, "lat_p95_s": float(np.percentile(lat, 95)) / 1000})
    mix = pd.Series([chosen[it["id"]] for it in scored]).value_counts().to_dict()
    md = [f"Policy: `{policy.name}`. Items scored: {len(scored)} of {len(cal)} cal items "
          f"(labelled templates: {', '.join(sorted(labelled))}).", "",
          "| Policy | Success | Cost per 1k requests ($) | Mean latency (s) | p95 latency (s) |", "|---|---:|---:|---:|---:|"]
    md += [f"| {r['policy']} | {r['success']:.1%} | {r['cost_per_1k']:.4f} | {r['lat_mean_s']:.2f} | {r['lat_p95_s']:.2f} |" for r in out]
    md += ["", f"Optimizer route mix: {mix}",
           f"Planner latency: p50 {np.percentile(planner_ms, 50):.2f} ms, p95 {np.percentile(planner_ms, 95):.2f} ms"]
    (RUNS / f"optimizer_sim_{policy.name}.md").write_text("\n".join(md) + "\n")
    (RUNS / f"optimizer_sim_{policy.name}.json").write_text(json.dumps({"rows": out, "mix": mix, "needed": sorted(needed)}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
