"""Ablations by exact replay on the test split's oracle rows.

Each variant removes one part of the system and is replayed on identical
stored outcomes, so differences are due to the removed part alone.

=====================  =======================================================
Full                   planner -> gate (tau for alpha = 0.1) -> diagnosis-driven
                       repair at the margin
No repair (tier-only)  same gate, but a rejected answer can only move one tier
                       up the ladder (a classic cascade step)
No planner (cascade)   always start at the small model, then tier-only
                       escalation under the same gate
No controller (router) the planner's single route; no gate, no repair
Cheapest-first oracle  not a system: cheapest successful route per item,
                       the ceiling any router could reach on these routes
=====================  =======================================================

"No learning" is measured by the drift experiment (``make drift``); "no
cache" and "no hedging" have no effect on a benchmark of unique questions
with the current labels and are reported as not applicable rather than
invented. Writes ``runs/bench/ablations.json``.
"""

from __future__ import annotations

import json

import numpy as np

from bench.harness import RUNS, load_split, to_request
from bench.replay_controller import Outcome, Replayer
from bench.train_estimator import ARTIFACT as EST_ARTIFACT
from bench.train_estimator import load_oracle, view_of
from bench.train_reliability import ARTIFACT as REL_ARTIFACT
from justenough.controller.controller import MarginalCompute, gate_for, load_gates
from justenough.estimator.model import NeedEstimator
from justenough.nodes.embed import get_embedder
from justenough.planner.optimizer import Optimizer
from justenough.reliability.fusion import FusionModel
from justenough.runtime import Runtime


def summary(name: str, outs: list[Outcome], note: str) -> dict[str, object]:
    return {"name": name, "n": len(outs), "success": float(np.mean([o.correct for o in outs])),
            "accepted": float(np.mean([o.accepted for o in outs])),
            "cost_per_1k": 1000 * float(np.mean([o.cost for o in outs])),
            "lat_mean_s": float(np.mean([o.lat_ms for o in outs])) / 1000, "note": note}


def main() -> None:
    test = load_split("test")
    df = load_oracle("test")
    table = {(r.item_id, r.template): r for r in df.itertuples()}
    labelled = set(df["template"])
    rt = Runtime.from_settings()
    policy = rt.policies.resolve("balanced", {}, {})
    est = NeedEstimator.load(EST_ARTIFACT)
    fusion = FusionModel.load(REL_ARTIFACT)
    gate = gate_for(load_gates(), 0.1)
    tau = gate.tau if gate and gate.certified else 1.01
    opt = Optimizer(rt.compiler)
    vecs = get_embedder().encode([it["input"]["text"] for it in test])
    ests, first = {}, {}
    for i, it in enumerate(test):
        ests[it["id"]] = est.estimate(view_of(it), vecs[i], explain=False)
        first[it["id"]] = opt.plan(to_request(it), ests[it["id"]], policy, has_kb=bool(it.get("kb")), allowed=labelled).chosen.template
    items = [it for it in test if (it["id"], first[it["id"]]) in table and (it["id"], "T2") in table]
    mco = MarginalCompute(rt.compiler)
    full = Replayer(items, table, ests, first, fusion, mco, policy)
    cascade = Replayer(items, table, ests, {it["id"]: "T2" for it in items}, fusion, mco, policy)

    def oracle(it: dict) -> Outcome:
        rows = [table[(it["id"], t)] for t in labelled if (it["id"], t) in table]
        ok = [r for r in rows if r.success]
        r = min(ok or rows, key=lambda r: (r.cost_usd, r.latency_ms))
        return Outcome(True, bool(r.success), 1.0, float(r.cost_usd), float(r.latency_ms), 0, str(r.template))

    rows = [
        summary("Full (planner + gate + repair)", full.outcomes(items, tau, "repair"), "the system as shipped, replayed"),
        summary("No repair (tier-only escalation)", full.outcomes(items, tau, "tier"), "value of diagnosis-driven repair"),
        summary("No planner (pure cascade from small)", cascade.outcomes(items, tau, "tier"), "value of graph-level planning"),
        summary("No controller (pure router)", [Outcome(True, bool(table[(it["id"], first[it["id"]])].success), 1.0,
                                                        float(table[(it["id"], first[it["id"]])].cost_usd),
                                                        float(table[(it["id"], first[it["id"]])].latency_ms), 0, first[it["id"]])
                                                for it in items], "value of the gate and repair loop"),
        summary("Cheapest-first oracle (ceiling)", [oracle(it) for it in items], "upper bound over the labelled routes"),
    ]
    out = {"tau": tau, "alpha": 0.1, "labelled_routes": sorted(labelled), "rows": rows,
           "not_applicable": {"no learning": "see the drift experiment", "no cache": "unique benchmark questions: no hits",
                              "no hedging": "hedged route not labelled"}}
    (RUNS / "bench").mkdir(parents=True, exist_ok=True)
    (RUNS / "bench" / "ablations.json").write_text(json.dumps(rows, indent=2))
    (RUNS / "bench" / "ablations_full.json").write_text(json.dumps(out, indent=2))
    for r in rows:
        print(f"{r['name']:<40} success {r['success']:.1%}  accepted {r['accepted']:.1%}  $/1k {r['cost_per_1k']:.4f}  "
              f"mean {r['lat_mean_s']:.2f}s")


if __name__ == "__main__":
    main()
