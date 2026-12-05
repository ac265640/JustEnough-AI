"""Engine: the whole product behind one call, independent of HTTP.

Wires the runtime (nodes, router, runner, trace store) to the trained
artefacts (need estimator, reliability engine, LTT gates) and the online
learner, and exposes:

* ``complete(request, policy, kb)``: estimate, plan, run, gate, repair,
  abstain, trace; returns the answer plus the full ``x_justenough`` record;
* ``passthrough(request, policy, template)``: run one fixed template with no
  controller (how the gateway serves the baselines);
* ``feedback(trace_id, correct)``: an outcome for the learner;
* ``what_if(trace_id, policy)``: re-plan a past request under another
  policy without any model call.

If the trained artefacts are missing (a fresh clone before ``make train``),
the engine starts in **cold-start mode**: an empty estimator (every route at
p = 0.5) and an uncertified gate, so it still answers, cheaply and flagged
"below guarantee", and says so in ``/readyz``.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from justenough.controller.controller import (
    Controller,
    ControllerResult,
    gate_for,
    load_gates,
    plan_graph,
)
from justenough.core.config import REPO_ROOT
from justenough.core.errors import PolicyViolation
from justenough.core.logging import get_logger
from justenough.core.policy import InferencePolicy
from justenough.core.types import PrivacyLevel, Request, Trace
from justenough.estimator.features import RequestView
from justenough.estimator.knn import KNNMemory
from justenough.estimator.model import NeedEstimator, _Head
from justenough.estimator.privacy import effective_privacy, redact
from justenough.learning.bandit import ArmBandit
from justenough.learning.learner import Learner
from justenough.nodes.cache import SemanticCache
from justenough.nodes.embed import get_embedder
from justenough.nodes.rag import PRESET_KB
from justenough.planner.optimizer import Optimizer
from justenough.runtime import Runtime

log = get_logger(__name__)
ART = REPO_ROOT / "artifacts"
ABSTAIN_TEXT = ("I can't answer this reliably enough for the requested confidence level. "
                "Please rephrase, add context, or relax the reliability target.")


class _PriorOnlyFusion:
    """Cold-start reliability: the route prior is the only signal."""

    def p_correct(self, signals: dict[str, float], template: str, prior_p: float) -> float:
        return prior_p


@dataclass(slots=True)
class TraceRecord:
    trace_id: str
    request: Request
    policy: InferencePolicy
    kb: str | None
    vec: Any
    result: ControllerResult | None
    created: float = field(default_factory=time.time)
    payload: dict[str, Any] = field(default_factory=dict)


class Engine:
    def __init__(self, rt: Runtime, estimator: NeedEstimator, fusion: Any, gates: dict[float, Any], cold: bool) -> None:
        self.rt, self.estimator, self.fusion, self.gates, self.cold = rt, estimator, fusion, gates, cold
        self.optimizer = Optimizer(rt.compiler)
        self.controller = Controller(rt, estimator, self.optimizer, fusion, gates)
        self.learner = Learner(estimator, self._bandit(estimator), rt.bus)
        self.controller.learner = self.learner
        # Tier 0: answers that passed the gate are reused for near-identical requests (see nodes/cache.py
        # for the conservative match rules). The benchmark turns this off, like learning, so every
        # measured request runs its route.
        self.cache_enabled = os.environ.get("JE_CACHE", "1") != "0"
        self.traces: OrderedDict[str, TraceRecord] = OrderedDict()
        self.max_traces = 2000
        self._bg: set[asyncio.Task[Any]] = set()

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _bandit(est: NeedEstimator) -> ArmBandit:
        mem = est.memory
        if len(mem) >= 16:
            outcomes = [{t: float(v) for t, v in zip(mem.templates, row, strict=True) if not np.isnan(v)} for row in mem._out]
            return ArmBandit.warm_start(mem._vecs, outcomes)
        return ArmBandit(np.eye(8, 384, dtype=np.float32))

    @classmethod
    async def create(cls, rt: Runtime | None = None) -> Engine:
        rt = rt or Runtime.from_settings()
        if cache_path := os.environ.get("JE_RESPONSE_CACHE"):
            # Demo safety net: replay recorded model responses (and record new
            # ones), so a live demo survives a busy free-tier endpoint.
            from justenough.providers.response_cache import ResponseCache

            rt.router.response_cache = ResponseCache(Path(cache_path))
        await rt.start()
        cold = False
        try:
            est = NeedEstimator.load(ART / "estimator.pkl")
        except FileNotFoundError:
            cold = True
            from sklearn.decomposition import PCA

            pca = PCA(n_components=16).fit(np.random.default_rng(0).normal(size=(64, 384)))
            tpl = ["T1", "T1d", "T1db", "T2", "T3", "T4", "T5"]
            est = NeedEstimator(tpl, KNNMemory(tpl), pca, {t: _Head() for t in tpl})
        try:
            from justenough.reliability.fusion import FusionModel

            fusion: Any = FusionModel.load(ART / "reliability.pkl")
        except FileNotFoundError:
            cold, fusion = True, _PriorOnlyFusion()
        gates = load_gates()
        if cold or not gates:
            log.warning("engine_cold_start", estimator=not cold, gates=bool(gates))
        return cls(rt, est, fusion, gates, cold or not gates)

    async def close(self, grace_s: float = 10.0) -> None:
        """Let trace writes and audits finish (bounded), then close the runtime.

        Cancelling an in-flight SQLite write and then disposing the engine
        under it can leave the task waiting forever on a stopped worker thread,
        so pending work is drained first.
        """
        if self._bg:
            _, pending = await asyncio.wait(set(self._bg), timeout=grace_s)
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.wait(pending, timeout=2.0)
        await self.rt.close()

    # ------------------------------------------------------------------ requests
    def tighten(self, request: Request, policy: InferencePolicy) -> tuple[Request, InferencePolicy, list[str]]:
        """Privacy: the stricter of the caller's level and what the text contains; redact when required."""
        level, finding = effective_privacy(policy.privacy, request.text)
        notes = []
        if level is not policy.privacy:
            notes.append(f"privacy tightened {policy.privacy.value} -> {level.value} ({', '.join(sorted(set(finding.kinds)))})")
            policy = policy.model_copy(update={"privacy": level})
        if level is PrivacyLevel.PII_REDACT and finding.spans:
            request.text = redact(request.text, finding)
            notes.append("personal data redacted before any cloud call")
        return request, policy, notes

    async def complete(self, request: Request, policy: InferencePolicy, kb: str | None = None) -> dict[str, Any]:
        kb = kb if kb is not None else PRESET_KB.get(request.preset)
        request, policy, notes = self.tighten(request, policy)
        if policy.privacy is PrivacyLevel.LOCAL_ONLY and not self.has_local_models:
            # The hosted demo has no on-device models: refuse rather than send private text to a cloud model.
            raise PolicyViolation("local_only privacy needs on-device models, and this deployment has none "
                                  "(the hosted demo); run the gateway locally with Ollama for private requests")
        trace = Trace(trace_id=request.trace_id, request=request)
        self.rt.bus.emit("request_received", trace.trace_id, preset=request.preset, policy=policy.name)
        vec = get_embedder().encode(request.text)
        res = self._cache_lookup(request, policy, kb, vec) or await self.controller.handle(request, policy, kb, trace)
        if res.route != "T0" and res.accepted and res.answer and self.cache_enabled and not request.images:
            self.rt.cache.put(request.text, res.answer, self._cache_ns(request, policy, kb), res.p_correct, vec=vec)
        trace.answer = res.answer if not res.abstained else None
        trace.abstained = res.abstained
        trace.below_guarantee = not res.accepted
        trace.termination_reason = "accepted" if res.accepted else ("abstained" if res.abstained else "best_effort")
        payload = {
            "trace_id": trace.trace_id, "route": res.route, "accepted": res.accepted, "abstained": res.abstained,
            "below_guarantee": not res.accepted, "p_correct": round(res.p_correct, 4), "tau": res.tau,
            "alpha": policy.alpha, "policy": policy.model_dump(mode="json"), "notes": notes,
            "cost_usd": round(trace.total_cost_usd, 7), "shadow_cost_usd": round(trace.total_shadow_cost_usd, 7),
            "latency_ms": round(res.latency_ms, 1), "need": res.estimate.get("need"), "estimate": res.estimate,
            "decision": res.decision, "replans": [r.as_dict() for r in res.replans], "plans": res.plans,
            "nodes": [{"node": r.node_id, "type": r.node_type, "status": r.status.value, "ms": round(r.ms, 1),
                       "cost_usd": r.cost_usd, "model": r.model, "signals": {k: round(v, 4) for k, v in r.signals.items()}}
                      for r in trace.node_results],
            "cold_start": self.cold,
        }
        self._remember(TraceRecord(trace.trace_id, request, policy, kb, vec, res, payload=payload))
        self.rt.bus.emit("request_finished", trace.trace_id, route=res.route, accepted=res.accepted, cost_usd=payload["cost_usd"],
                         latency_ms=payload["latency_ms"], p_correct=payload["p_correct"])
        self._persist(trace, policy, payload)
        if res.answer and self.learner.should_audit(res.route, res.accepted):
            self._spawn(self._shadow_audit(trace.trace_id, request, policy, kb, res.answer, res.route, vec))
        return {"answer": res.answer if not res.abstained else ABSTAIN_TEXT, "x_justenough": payload}

    @staticmethod
    def _cache_ns(request: Request, policy: InferencePolicy, kb: str | None) -> str:
        return SemanticCache.namespace(request.preset, policy.privacy.value, kb or "none")

    def _cache_lookup(self, request: Request, policy: InferencePolicy, kb: str | None, vec: Any) -> ControllerResult | None:
        """Tier 0: a certified earlier answer to the same question, if the cache's strict match rules allow it."""
        if not self.cache_enabled or request.images:
            return None
        t0 = time.perf_counter()
        est = self.estimator.estimate(RequestView(request.text, False, kb), vec)
        hit = self.rt.cache.get(request.text, self._cache_ns(request, policy, kb), vec=vec, risk_high=est.need.risk_class == "high")
        if hit is None:
            return None
        gate = gate_for(self.gates, policy.alpha)
        tau = gate.tau if gate and gate.certified else 1.0
        if hit.entry.p_correct < tau:  # stored under a looser alpha: not good enough for this caller
            return None
        how = "exact text" if hit.exact else f"cosine {hit.similarity:.3f}, same numbers and names"
        self.rt.bus.emit("cache_hit", request.trace_id, similarity=round(hit.similarity, 4))
        return ControllerResult(
            answer=str(hit.entry.answer), accepted=True, abstained=False, p_correct=hit.entry.p_correct, route="T0",
            latency_ms=(time.perf_counter() - t0) * 1000.0, estimate=est.as_dict(), tau=tau,
            decision={"chosen": {"route": "T0", "p_success": round(hit.entry.p_correct, 4), "p_source": "cache", "est_cost_usd": 0.0,
                                 "est_latency_ms": 0.0, "est_latency_p95_ms": 0.0, "utility": 0.0, "feasible": True, "rejected_because": None},
                      "policy": policy.name, "planner_ms": 0.0, "routes_not_taken": [],
                      "why": [f"answer cache: a certified answer to the same question ({how})"]},
            plans=[{"step": 0, "label": "answer cache", "template": "T0", "layers": [["cache"]],
                    "nodes": [{"id": "cache", "node": "cache", "optional": False}], "edges": [], "output": "cache"}],
        )

    async def passthrough(self, request: Request, policy: InferencePolicy, template: str, kb: str | None = None) -> dict[str, Any]:
        kb = kb if kb is not None else PRESET_KB.get(request.preset)
        trace = Trace(trace_id=request.trace_id, request=request)
        plan = self.rt.compiler.compile(template, request, policy)
        for pn in plan.nodes.values():
            if pn.node == "rag_hybrid" and kb:
                pn.params["kb"] = kb
        t0 = time.perf_counter()
        res = await self.rt.runner.run(plan, request, trace, policy)
        payload = {"trace_id": trace.trace_id, "route": template, "passthrough": True, "cost_usd": round(res.cost_usd, 7),
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "status": res.status,
                   "plans": [plan_graph(plan, 0, f"fixed {template}")],
                   "nodes": [{"node": r.node_id, "type": r.node_type, "status": r.status.value, "ms": round(r.ms, 1),
                              "cost_usd": r.cost_usd, "model": r.model} for r in trace.node_results]}
        return {"answer": res.answer, "x_justenough": payload}

    # ------------------------------------------------------------------ learning & replay
    def feedback(self, trace_id: str, correct: bool) -> bool:
        rec = self.traces.get(trace_id)
        if rec is None or rec.result is None:
            return False
        self.learner.observe(trace_id, rec.request.text, rec.vec, rec.result.route, correct, p_correct=rec.result.p_correct,
                             source="feedback")
        self.rt.bus.emit("feedback", trace_id, correct=correct, route=rec.result.route)
        return True

    def what_if(self, trace_id: str, policy: InferencePolicy) -> dict[str, Any] | None:
        rec = self.traces.get(trace_id)
        if rec is None:
            return None
        est = self.estimator.estimate(RequestView(rec.request.text, bool(rec.request.images), rec.kb), rec.vec)
        est.p_success = self.learner.adjust(rec.vec, est.p_success)
        d = self.optimizer.plan(rec.request, est, policy, has_kb=rec.kb is not None)
        gate = gate_for(self.gates, policy.alpha)
        return {"trace_id": trace_id, "policy": policy.model_dump(mode="json"), "decision": d.as_dict(),
                "tau": gate.tau if gate and gate.certified else None, "original_route": rec.result.route if rec.result else None}

    async def _shadow_audit(self, trace_id: str, request: Request, policy: InferencePolicy, kb: str | None, answer: str,
                            route: str, vec: Any) -> None:
        audit_tpl = "T8" if kb else "T7"
        try:
            out = await self.passthrough(Request(text=request.text, images=request.images, preset=request.preset,
                                                 caller_id="shadow-audit"), policy, audit_tpl, kb)
        except Exception as exc:  # an audit must never affect serving
            log.warning("shadow_audit_failed", trace_id=trace_id, error=str(exc))
            return
        if out["answer"]:
            self.learner.record_audit(trace_id, request.text, vec, route, answer, out["answer"], get_embedder())

    # ------------------------------------------------------------------ plumbing
    def _remember(self, rec: TraceRecord) -> None:
        self.traces[rec.trace_id] = rec
        while len(self.traces) > self.max_traces:
            self.traces.popitem(last=False)

    def _spawn(self, coro: Any) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    def _persist(self, trace: Trace, policy: InferencePolicy, payload: dict[str, Any]) -> None:
        async def write() -> None:
            try:
                await self.rt.store.write_request(trace.request, policy.model_dump(mode="json"), payload.get("need"))
                await self.rt.store.write_node_runs(trace.trace_id, trace.node_results)
                await self.rt.store.write_trace(trace)
            except Exception as exc:
                log.warning("trace_persist_failed", trace_id=trace.trace_id, error=str(exc))

        self._spawn(write())

    def recent(self, n: int = 50) -> list[dict[str, Any]]:
        return [r.payload | {"question": r.request.text[:200], "created": r.created} for r in list(self.traces.values())[-n:]][::-1]

    @property
    def has_local_models(self) -> bool:
        return any(self.rt.router.role(r).local for r in self.rt.router.roles)

    def status(self) -> dict[str, Any]:
        return {"cold_start": self.cold, "hosted": not self.has_local_models, "templates": self.estimator.templates,
                "gates": {str(a): {"tau": g.tau, "certified": g.certified} for a, g in self.gates.items()},
                "circuits": self.rt.router.circuit_states(), "learner": self.learner.status(),
                "bandit": self.learner.bandit.table()}
