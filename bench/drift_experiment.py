"""Controlled drift injection: does routing get cheaper on a new domain?

Setup
* One slice is held out as the "new domain" (default ``mock_db``). The need
  estimator and the bandit are trained on train **without** that slice, so
  at the start the system has never seen such requests.
* The new domain's cal items arrive as a stream (fixed shuffled order).
  Each request is planned by the optimizer under the balanced policy over
  the labelled routes; its real outcome, cost and latency come from the cal
  oracle table.
* **With learning**: after each request the ground-truth outcome is fed to
  the learner (kNN memory write + bandit update), as feedback or shadow
  audits would in production. **Without learning**: nothing is written.

The curve reports, per window of requests, success and real cost per
request for both runs. Everything is replayed from stored runs, so the
experiment is exact and free to rerun.

Usage: ``python -m bench.drift_experiment [--domain mock_db] [--window 10]``
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

import numpy as np

from bench.harness import RUNS, load_split, to_request
from bench.train_estimator import TEMPLATES, labels_of, load_oracle, view_of
from justenough.estimator.model import NeedEstimator
from justenough.learning.bandit import ArmBandit
from justenough.learning.learner import Learner
from justenough.nodes.embed import get_embedder
from justenough.planner.optimizer import Optimizer
from justenough.runtime import Runtime


def run_stream(stream: list[dict[str, Any]], vecs: np.ndarray, est: NeedEstimator, bandit: ArmBandit, opt: Optimizer,
               table: dict[tuple[str, str], Any], labelled: set[str], policy: Any, learn: bool) -> list[dict[str, Any]]:
    learner = Learner(est, bandit, enabled=learn)
    out = []
    for i, it in enumerate(stream):
        e = est.estimate(view_of(it), vecs[i], explain=False)
        e.p_success = learner.adjust(vecs[i], e.p_success)
        avail = {t for t in labelled if (it["id"], t) in table}
        d = opt.plan(to_request(it), e, policy, has_kb=bool(it.get("kb")), allowed=avail)
        r = table[(it["id"], d.chosen.template)]
        out.append({"i": i, "route": d.chosen.template, "success": bool(r.success), "cost": float(r.cost_usd),
                    "shadow": float(r.shadow_cost_usd), "lat_ms": float(r.latency_ms)})
        learner.observe(f"stream-{it['id']}", it["input"]["text"], vecs[i], d.chosen.template, bool(r.success))
    return out


def windows(rows: list[dict[str, Any]], w: int) -> list[dict[str, float]]:
    return [{"start": s, "success": float(np.mean([r["success"] for r in rows[s:s + w]])),
             "cost_per_1k": 1000 * float(np.mean([r["cost"] for r in rows[s:s + w]])),
             "lat_mean_s": float(np.mean([r["lat_ms"] for r in rows[s:s + w]])) / 1000}
            for s in range(0, len(rows), w)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", default="mock_db")
    ap.add_argument("--window", type=int, default=10)
    a = ap.parse_args()

    train = [it for it in load_split("train") if it["slice"] != a.domain]
    df_tr, df_cal = load_oracle("train"), load_oracle("cal")
    lab_tr = labels_of(df_tr)
    templates = [t for t in TEMPLATES if t in set(df_tr["template"])]
    labelled = set(df_cal["template"])
    table = {(r.item_id, r.template): r for r in df_cal.itertuples()}
    stream = [it for it in load_split("cal") if it["slice"] == a.domain]
    random.Random(2026).shuffle(stream)

    emb = get_embedder()
    vtr = emb.encode([it["input"]["text"] for it in train])
    vs = emb.encode([it["input"]["text"] for it in stream])
    rt = Runtime.from_settings()
    policy = rt.policies.resolve("balanced", {}, {})
    opt = Optimizer(rt.compiler)

    results = {}
    for learn in (False, True):
        ids = [it["id"] for it in train]
        est = NeedEstimator.fit(ids, [view_of(it) for it in train], vtr, {i: lab_tr[i] for i in ids if i in lab_tr}, templates)
        bandit = ArmBandit.warm_start(vtr, [lab_tr.get(i, {}) for i in ids])
        results["with_learning" if learn else "without_learning"] = run_stream(stream, vs, est, bandit, opt, table, labelled,
                                                                              policy, learn)
    curves = {k: windows(v, a.window) for k, v in results.items()}
    md = [f"New domain: `{a.domain}` ({len(stream)} cal requests, held out of training). Window = {a.window} requests.", "",
          "| Window | Success (no learning) | Success (learning) | Cost per 1k, no learning ($) | Cost per 1k, learning ($) | "
          "Latency, no learning (s) | Latency, learning (s) |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for wn, wl in zip(curves["without_learning"], curves["with_learning"], strict=True):
        md.append(f"| {wn['start']}-{wn['start'] + a.window - 1} | {wn['success']:.0%} | {wl['success']:.0%} | {wn['cost_per_1k']:.4f} | "
                  f"{wl['cost_per_1k']:.4f} | {wn['lat_mean_s']:.2f} | {wl['lat_mean_s']:.2f} |")
    for k, v in results.items():
        mix: dict[str, int] = {}
        for r in v:
            mix[r["route"]] = mix.get(r["route"], 0) + 1
        md.append(f"\n{k.replace('_', ' ')}: success {np.mean([r['success'] for r in v]):.1%}, cost per 1k "
                  f"${1000 * np.mean([r['cost'] for r in v]):.4f}, routes {mix}")
    (RUNS / f"drift_{a.domain}.md").write_text("\n".join(md) + "\n")
    (RUNS / f"drift_{a.domain}.json").write_text(json.dumps({"curves": curves, "rows": results}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
