"""Self-optimization: bandit, drift alarms, rolling recalibration, learner, shadow audits."""

from __future__ import annotations

import numpy as np

from justenough.core.events import EventBus
from justenough.estimator.features import RequestView
from justenough.estimator.model import NeedEstimator
from justenough.learning.bandit import ArmBandit
from justenough.learning.drift import DriftMonitor, PageHinkley, RollingCalibrator
from justenough.learning.learner import Learner, answers_agree


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def blobs(n: int, rng: np.random.Generator) -> tuple[np.ndarray, list[int]]:
    centres = [unit(rng.normal(size=384)) for _ in range(8)]
    labels = [i % 8 for i in range(n)]
    return np.stack([unit(centres[c] * 5 + rng.normal(size=384) * 0.1) for c in labels]), labels


def test_bandit_warm_start_and_live_adjustment() -> None:
    rng = np.random.default_rng(0)
    vecs, labels = blobs(160, rng)
    outcomes = [{"T2": float(c < 4), "T3": 1.0} for c in labels]
    b = ArmBandit.warm_start(vecs, outcomes)
    v_easy = vecs[labels.index(0)]
    assert b.cell(b.cluster(v_easy), "small").mean > 0.8
    assert b.adjust(v_easy, {"T2": 0.3}) == {"T2": 0.3}  # no live evidence: estimator untouched
    for _ in range(30):
        b.update(v_easy, "T2", success=False)
    assert b.adjust(v_easy, {"T2": 0.9})["T2"] < 0.6
    assert set(b.sample(v_easy)) >= {"small", "strong"}


def test_page_hinkley_and_drift_monitor() -> None:
    ph = PageHinkley(delta=0.02, threshold=3.0)
    assert not any(ph.update(0.0) for _ in range(100))
    assert any(ph.update(0.5) for _ in range(50))
    d = DriftMonitor()
    for _ in range(30):
        d.observe_input(0.3)
    assert d.input_alarm and d.status()["novel_share"] == 1.0


def test_rolling_calibrator_fixes_overconfidence() -> None:
    rc = RollingCalibrator(min_n=50)
    rng = np.random.default_rng(1)
    for _ in range(200):
        rc.add(0.9, bool(rng.random() < 0.5))
    assert rc.refit()
    assert abs(rc(0.9) - 0.5) < 0.1


def test_learner_writes_memory_and_catches_with_audit() -> None:
    rng = np.random.default_rng(2)
    vecs, _ = blobs(64, rng)
    ids = [f"i{i}" for i in range(64)]
    est = NeedEstimator.fit(ids, [RequestView(f"q{i}") for i in range(64)], vecs, {i: {"T2": 1.0} for i in ids}, ["T2"])
    seen: list[str] = []

    class Bus(EventBus):
        def emit(self, type_: str, trace_id: str, **data: object) -> None:
            seen.append(type_)

    bus = Bus()
    lr = Learner(est, ArmBandit.warm_start(vecs, [{"T2": 1.0}] * 64), bus, audit_rate=1.0)
    n0 = len(est.memory)
    lr.observe("new1", "q", vecs[0], "T2", False, p_correct=0.9)
    assert len(est.memory) == n0 + 1 and lr.n_observed == 1
    assert lr.should_audit("T2", accepted=True) and not lr.should_audit("T7", accepted=True)
    assert lr.record_audit("new2", "q", vecs[1], "T2", "The answer is 42.", "It is 41.") is False
    assert "shadow_audit_caught" in seen and lr.status()["shadow_catches"] == 1
    lr.enabled = False
    lr.observe("new3", "q", vecs[2], "T2", True)
    assert lr.n_observed == 2


def test_answers_agree() -> None:
    assert answers_agree("Total: 1,234.50", "It comes to 1234.5 rupees")
    assert not answers_agree("42", "43")
    assert answers_agree("Paris", "paris")
