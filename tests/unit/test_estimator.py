from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from justenough.core.types import PrivacyLevel, RiskClass
from justenough.estimator.features import FEATURE_NAMES, RequestView, featurize, tool_type
from justenough.estimator.knn import KNNMemory
from justenough.estimator.model import NeedEstimator
from justenough.estimator.privacy import classify, effective_privacy, luhn_ok, redact, verhoeff_ok


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_features_shape_and_flags() -> None:
    f = dict(zip(FEATURE_NAMES, featurize(RequestView("What is 18% GST on 4500?", kb="fintech")), strict=True))
    assert f["has_percent"] == 1.0 and f["kb_fintech"] == 1.0 and f["has_kb"] == 1.0
    assert len(featurize(RequestView("hi"))) == len(FEATURE_NAMES)


@pytest.mark.parametrize(
    ("text", "tool"),
    [("Status of order ORD-10423?", "mock_db"), ("How many days between 2026-01-01 and 2026-03-01?", "datetime_units"),
     ("Convert 12 feet to metres.", "datetime_units"), ("Calculate (243 + 1750) * 88.", "calc"), ("Who wrote Hamlet?", None)],
)
def test_tool_type(text: str, tool: str | None) -> None:
    assert tool_type(RequestView(text))[1] == tool


def test_privacy_levels() -> None:
    assert luhn_ok("4111 1111 1111 1111") and not luhn_ok("4111 1111 1111 1112")
    assert classify("My card is 4111 1111 1111 1111").level is PrivacyLevel.LOCAL_ONLY
    assert classify("Order total 1234 5678 9012 3456").level is not PrivacyLevel.LOCAL_ONLY
    assert classify("Aadhaar 2345 6789 0124").level is (PrivacyLevel.LOCAL_ONLY if verhoeff_ok("234567890124") else PrivacyLevel.PII_REDACT)
    assert classify("Email me at a.b@example.com").level is PrivacyLevel.PII_REDACT
    assert classify("PAN ABCDE1234F please").level is PrivacyLevel.LOCAL_ONLY
    assert classify("What is the capital of France?").level is PrivacyLevel.PUBLIC
    assert "[REDACTED]" in redact("mail x@y.com now")
    lvl, _ = effective_privacy(PrivacyLevel.LOCAL_ONLY, "nothing sensitive")
    assert lvl is PrivacyLevel.LOCAL_ONLY  # never relaxes the caller's level


def test_knn_rate_and_exclusion() -> None:
    m = KNNMemory(["A", "B"], k=3)
    base = unit(np.ones(384))
    for i in range(5):
        m.add(f"x{i}", "t", unit(base + 0.01 * i), {"A": 1.0, "B": 0.0})
    r = m.query(base)
    assert r.rate["A"] > 0.7 and r.rate["B"] < 0.3 and r.max_sim > 0.99
    r2 = m.query(base, exclude="x0")
    assert all(n.item_id != "x0" for n in r2.neighbours)
    assert KNNMemory(["A"]).query(base).rate["A"] == 0.5


def test_estimator_fit_predict_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    ids, views, vecs, labels = [], [], [], {}
    for i in range(120):
        math = i % 2 == 0
        text = f"Calculate {i} + {i * 3} * 2" if math else f"Who painted picture number {i}?"
        v = unit(rng.normal(size=384) + (3.0 if math else -3.0))
        ids.append(f"i{i}")
        views.append(RequestView(text))
        vecs.append(v)
        labels[f"i{i}"] = {"T1": float(math), "T2": float(not math)}
    est = NeedEstimator.fit(ids, views, np.stack(vecs), labels, ["T1", "T2"])
    assert est.heads["T1"].learned
    e = est.estimate(RequestView("Calculate 7 + 9 * 2"), unit(rng.normal(size=384) + 3.0))
    assert e.p_success["T1"] > 0.7 > e.p_success["T2"]
    assert e.need.tool_type == "calc" and e.need.risk_class is RiskClass.LOW
    assert e.contributions and e.neighbours and e.ms < 50
    est.save(tmp_path / "est.pkl")
    e2 = NeedEstimator.load(tmp_path / "est.pkl").estimate(RequestView("Calculate 7 + 9 * 2"), unit(np.ones(384) * 3.0))
    assert set(e2.p_success) == {"T1", "T2"}
