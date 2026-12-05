"""Online learner: turns outcomes into cheaper routing over time.

Outcome sources, in order of trust:
1. **Feedback** (``/v1/feedback``): the caller says the answer was right or wrong.
2. **Shadow audits**: a small sample of accepted answers from cheap routes is
   re-answered in the background by the strong verified route; a
   disagreement is recorded as a failure of the cheap route ("caught by
   shadow audit") and emitted to the event feed.
3. Benchmark streams with ground truth (the drift experiment).

Each outcome
* writes the request into the estimator's kNN memory (the "requests like
  this" evidence the estimator reads at the next request),
* updates the bandit cell (cluster, macro-arm),
* feeds the drift monitor and the rolling calibrator.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from justenough.core.events import EventBus
from justenough.estimator.model import NeedEstimator
from justenough.learning.bandit import ArmBandit
from justenough.learning.drift import DriftMonitor, RollingCalibrator
from justenough.planner.templates import TEMPLATES

CHEAP_ARMS = {"cache/tool", "small", "rag+medium"}
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def answers_agree(a: str, b: str, embedder: Any = None, cos_t: float = 0.85) -> bool:
    """Same final number, same option letter, or (free text) embedding cosine above ``cos_t``."""
    na, nb = _NUM.findall(a.replace(",", "")), _NUM.findall(b.replace(",", ""))
    if na and nb and len(a) < 300 and len(b) < 300:
        try:
            return abs(float(na[-1]) - float(nb[-1])) <= max(0.01, 0.01 * abs(float(nb[-1])))
        except ValueError:
            pass
    if embedder is None:
        return a.strip().lower() == b.strip().lower()
    va, vb = embedder.encode([a, b])
    return float(va @ vb) > cos_t


@dataclass(slots=True)
class Learner:
    estimator: NeedEstimator
    bandit: ArmBandit
    bus: EventBus | None = None
    audit_rate: float = 0.05
    drift: DriftMonitor = field(default_factory=DriftMonitor)
    calibrator: RollingCalibrator = field(default_factory=RollingCalibrator)
    enabled: bool = True
    n_observed: int = 0
    caught: list[dict[str, Any]] = field(default_factory=list)
    rng: random.Random = field(default_factory=lambda: random.Random(2026))

    def adjust(self, vec: np.ndarray, p: dict[str, float]) -> dict[str, float]:
        return self.bandit.adjust(vec, p) if self.enabled else p

    def observe(self, item_id: str, text: str, vec: np.ndarray, template: str, success: bool, *,
                p_correct: float | None = None, source: str = "feedback") -> None:
        if not self.enabled:
            return
        self.estimator.memory.add(item_id, text, vec, {template: float(success)})
        if template in TEMPLATES:
            self.bandit.update(vec, template, success)
        if p_correct is not None:
            self.drift.observe_outcome(p_correct, success)
            self.calibrator.add(p_correct, success)
            if self.drift.calib_alarm and self.calibrator.refit():
                self._emit("recalibrated", window=len(self.calibrator.buf))
                self.drift.calib_alarm = False
                self.drift.ph.reset()
        self.n_observed += 1

    def should_audit(self, template: str, accepted: bool) -> bool:
        return (self.enabled and accepted and template in TEMPLATES and TEMPLATES[template].arm in CHEAP_ARMS
                and self.rng.random() < self.audit_rate)

    def record_audit(self, item_id: str, text: str, vec: np.ndarray, template: str, cheap: str, strong: str,
                     embedder: Any = None) -> bool:
        agree = answers_agree(cheap, strong, embedder)
        self.observe(item_id, text, vec, template, agree, source="shadow_audit")
        if not agree:
            event = {"item_id": item_id, "route": template, "question": text[:160], "cheap_answer": cheap[:160],
                     "audit_answer": strong[:160]}
            self.caught.append(event)
            self._emit("shadow_audit_caught", **event)
        return agree

    def _emit(self, kind: str, **data: Any) -> None:
        if self.bus is not None:
            self.bus.emit(kind, "-", **data)

    def status(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "observed": self.n_observed, "memory_size": len(self.estimator.memory),
                "shadow_catches": len(self.caught), "drift": self.drift.status()}
