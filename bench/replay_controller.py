"""Replay the full controller on cal oracle rows; fit and check the LTT gate.

Because the oracle table records what every labelled template actually did
on every cal item, the whole adaptive pipeline (plan -> gate -> diagnose ->
repair -> ... -> accept / abstain) can be replayed exactly, at any gate
threshold, without new model calls. A repair is replayed as the stored run
of its route (partial regeneration and hand-off need live calls, so in replay
they count as regenerations without their reuse advantage: a conservative
choice). Cost and latency add up along the replayed steps.

Outputs
1. **Gate fitting**: for alpha in {0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3}, tau is fitted with
   Learn-then-Test on a random half of cal (cal-A) by replaying the pipeline
   at every candidate tau, then the realised error among accepted answers
   is measured on the other half (cal-B). Production gates are then fitted
   on all of cal and written to ``artifacts/gates.json``.
2. **Repair vs tier-only escalation** at each alpha on cal-B: diagnosis-driven
   repair against a controller that can only move up the tier ladder.
3. **No controller**: the planner's single route with no gate (for reference).

Usage: ``python -m bench.replay_controller``
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from bench.harness import RUNS, load_split, to_request
from bench.train_estimator import ARTIFACT as EST_ARTIFACT
from bench.train_estimator import load_oracle, view_of
from bench.train_reliability import ARTIFACT as REL_ARTIFACT
from justenough.controller.controller import GATES_FILE, MAX_STEPS, MarginalCompute
from justenough.controller.diagnoser import TIER_UP, Repair, diagnose
from justenough.controller.gate import GateFit, ltt_select
from justenough.estimator.model import Estimate, NeedEstimator
from justenough.nodes.embed import get_embedder
from justenough.planner.optimizer import Optimizer, predicted_p
from justenough.reliability.fusion import FusionModel
from justenough.runtime import Runtime

ALPHAS = (0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3)
GRID = np.round(np.arange(0.975, 0.29, -0.025), 3)


@dataclass(slots=True)
class Outcome:
    accepted: bool
    correct: bool
    p: float
    cost: float
    lat_ms: float
    steps: int
    route: str


class Replayer:
    def __init__(self, items: list[dict[str, Any]], table: dict[tuple[str, str], Any], ests: dict[str, Estimate],
                 first: dict[str, str], fusion: FusionModel, mco: MarginalCompute, policy: Any) -> None:
        self.items, self.table, self.ests, self.first = items, table, ests, first
        self.fusion, self.mco, self.policy = fusion, mco, policy
        self.labelled = {t for _, t in table}
        self._p: dict[tuple[str, str], float] = {}
        self._req = {it["id"]: to_request(it) for it in items}

    def p_of(self, iid: str, route: str) -> float:
        key = (iid, route)
        if key not in self._p:
            r = self.table[key]
            sig = json.loads(r.signals) if isinstance(r.signals, str) else dict(r.signals)
            prior, _ = predicted_p(self.ests[iid], route, ())
            self._p[key] = 0.0 if not r.answer else float(self.fusion.p_correct(sig, route, prior))
        return self._p[key]

    def run(self, it: dict[str, Any], tau: float, mode: str = "repair") -> Outcome:
        iid, est = it["id"], self.ests[it["id"]]
        route = self.first[iid]
        r = self.table[(iid, route)]
        cost, lat = float(r.cost_usd), float(r.latency_ms)
        best_route, best_p = route, self.p_of(iid, route)
        tried = {route}
        steps = 0
        while best_p < tau and steps < MAX_STEPS:
            sig = json.loads(r.signals) if isinstance(r.signals, str) else dict(r.signals)
            if mode == "repair":
                repairs = diagnose(route, sig, est.need, has_kb=bool(it.get("kb")), tool_failed=r.status == "failed").repairs
            else:
                up = TIER_UP.get(route)
                repairs = [Repair(up, "regenerate", "tier-only")] if up else []
            repairs = [Repair(x.route, "regenerate", x.reason) for x in repairs
                       if x.route in self.labelled and x.route not in tried and (iid, x.route) in self.table]
            if mode == "tier":
                # Tier-only may skip unlabelled rungs to the next labelled one.
                nxt = TIER_UP.get(route)
                while nxt and not repairs:
                    if nxt in self.labelled and nxt not in tried and (iid, nxt) in self.table:
                        repairs = [Repair(nxt, "regenerate", "tier-only")]
                    nxt = TIER_UP.get(nxt)
            priced = self.mco.price(repairs, est, best_p, self._req[iid], self.policy, cost, lat)
            choice = self.mco.choose(priced) if mode == "repair" else (priced[0] if priced else None)
            if choice is None:
                break
            route = choice.repair.route
            tried.add(route)
            r = self.table[(iid, route)]
            cost += float(r.cost_usd)
            lat += float(r.latency_ms)
            steps += 1
            if (p := self.p_of(iid, route)) >= best_p:
                best_route, best_p = route, p
        correct = bool(self.table[(iid, best_route)].success)
        return Outcome(best_p >= tau, correct, best_p, cost, lat, steps, best_route)

    def outcomes(self, items: list[dict[str, Any]], tau: float, mode: str = "repair") -> list[Outcome]:
        return [self.run(it, tau, mode) for it in items]


def fit_by_replay(rep: Replayer, items: list[dict[str, Any]], alpha: float, mode: str = "repair") -> GateFit:
    """LTT over thresholds, each scored by replaying the whole pipeline at that threshold."""
    stats = []
    for tau in sorted(GRID, reverse=True):
        outs = rep.outcomes(items, float(tau), mode)
        stats.append((float(tau), sum(o.accepted for o in outs), sum(o.accepted and not o.correct for o in outs)))
    return ltt_select(stats, alpha, 0.1, n_total=len(items))


def summarise(outs: list[Outcome]) -> dict[str, float]:
    acc = [o for o in outs if o.accepted]
    return {
        "n": len(outs), "coverage": len(acc) / max(len(outs), 1),
        "risk_accepted": (sum(not o.correct for o in acc) / len(acc)) if acc else float("nan"),
        "success_overall": float(np.mean([o.correct for o in outs])),
        "accepted_correct": sum(o.correct for o in acc) / max(len(outs), 1),
        "cost_per_1k": 1000 * float(np.mean([o.cost for o in outs])),
        "lat_mean_s": float(np.mean([o.lat_ms for o in outs])) / 1000,
        "mean_steps": float(np.mean([o.steps for o in outs])),
    }


def main() -> None:
    cal = load_split("cal")
    df = load_oracle("cal")
    table = {(r.item_id, r.template): r for r in df.itertuples()}
    labelled = set(df["template"])
    rt = Runtime.from_settings()
    policy = rt.policies.resolve("balanced", {}, {})
    est_model = NeedEstimator.load(EST_ARTIFACT)
    fusion = FusionModel.load(REL_ARTIFACT)
    opt = Optimizer(rt.compiler)
    vecs = get_embedder().encode([it["input"]["text"] for it in cal])
    ests, first = {}, {}
    for i, it in enumerate(cal):
        ests[it["id"]] = est_model.estimate(view_of(it), vecs[i], explain=False)
        first[it["id"]] = opt.plan(to_request(it), ests[it["id"]], policy, has_kb=bool(it.get("kb")), allowed=labelled).chosen.template
    items = [it for it in cal if (it["id"], first[it["id"]]) in table]
    rep = Replayer(items, table, ests, first, fusion, MarginalCompute(rt.compiler), policy)

    rng = random.Random(2026)
    shuffled = items[:]
    rng.shuffle(shuffled)
    half = len(shuffled) // 2
    cal_a, cal_b = shuffled[:half], shuffled[half:]

    validity, compare, gates = [], [], {}
    for alpha in ALPHAS:
        g = fit_by_replay(rep, cal_a, alpha)
        tau = g.tau if g.certified else 1.01
        sb = summarise(rep.outcomes(cal_b, tau))
        validity.append({"alpha": alpha, "tau": g.tau, "certified": g.certified, "n_accepted_fit": g.n_accepted,
                         "errors_fit": g.n_errors, **{f"heldout_{k}": v for k, v in sb.items()}})
        gt = fit_by_replay(rep, cal_a, alpha, mode="tier")
        st = summarise(rep.outcomes(cal_b, gt.tau if gt.certified else 1.01, mode="tier"))
        compare.append({"alpha": alpha, "repair": sb, "tier_only": st})
        gfull = fit_by_replay(rep, items, alpha)
        gates[str(alpha)] = {"delta": gfull.delta, "tau": gfull.tau, "n_accepted": gfull.n_accepted, "n_errors": gfull.n_errors,
                             "p_value": gfull.p_value, "certified": gfull.certified, "path": gfull.path}
    single = summarise([Outcome(True, bool(table[(it["id"], first[it["id"]])].success), 1.0,
                                float(table[(it["id"], first[it["id"]])].cost_usd), float(table[(it["id"], first[it["id"]])].latency_ms),
                                0, first[it["id"]]) for it in cal_b])

    GATES_FILE.parent.mkdir(parents=True, exist_ok=True)
    GATES_FILE.write_text(json.dumps(gates, indent=2))
    md = [f"Replayed on cal oracle rows (labelled routes: {', '.join(sorted(labelled))}). Gate fitted on cal-A "
          f"(n={len(cal_a)}), measured on held-out cal-B (n={len(cal_b)}). delta = 0.1.", "",
          "| alpha | tau | Certified | Held-out error among accepted | Coverage | Accepted and correct | Cost per 1k ($) | Mean latency (s) |",
          "|---:|---:|---|---:|---:|---:|---:|---:|"]
    for v in validity:
        md.append(f"| {v['alpha']} | {v['tau']:.3f} | {'yes' if v['certified'] else 'no'} | {v['heldout_risk_accepted']:.3f} | "
                  f"{v['heldout_coverage']:.1%} | {v['heldout_accepted_correct']:.1%} | {v['heldout_cost_per_1k']:.4f} | {v['heldout_lat_mean_s']:.2f} |")
    md += ["", "Repair vs tier-only escalation on cal-B (each with its own LTT gate):", "",
           "| alpha | Controller | Coverage | Error among accepted | Accepted and correct | Cost per 1k ($) | Mean latency (s) | Mean repair steps |",
           "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for c in compare:
        for name in ("repair", "tier_only"):
            s = c[name]
            md.append(f"| {c['alpha']} | {'diagnosis-driven repair' if name == 'repair' else 'tier-only escalation'} | {s['coverage']:.1%} | "
                      f"{s['risk_accepted']:.3f} | {s['accepted_correct']:.1%} | {s['cost_per_1k']:.4f} | {s['lat_mean_s']:.2f} | {s['mean_steps']:.2f} |")
    md += ["", f"No controller (planner's single route, no gate) on cal-B: success {single['success_overall']:.1%}, "
           f"cost per 1k ${single['cost_per_1k']:.4f}, mean latency {single['lat_mean_s']:.2f} s.",
           "", "Production gates (fitted on all of cal): " + ", ".join(f"alpha {a}: tau {g['tau']:.3f}"
                                                                       f"{'' if g['certified'] else ' (not certified)'}" for a, g in gates.items())]
    (RUNS / "controller_replay.md").write_text("\n".join(md) + "\n")
    (RUNS / "controller_replay.json").write_text(json.dumps({"validity": validity, "compare": compare, "single": single,
                                                             "gates": gates}, indent=2, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
