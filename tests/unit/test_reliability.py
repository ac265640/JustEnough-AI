from __future__ import annotations

from pathlib import Path

import numpy as np

from justenough.reliability.fusion import (
    FusionModel,
    ece,
    feature_names,
    reliability_curve,
    signal_vector,
)


def test_signal_vector_handles_missing_and_prefixed() -> None:
    x = signal_vector({"gen.prob_mean": 0.9, "answer_len": 40.0, "tool.ok": 1.0}, "T1", 0.8)
    names = feature_names()
    assert len(x) == len(names)
    assert x[names.index("prob_mean")] == 0.9 and x[names.index("has_prob_mean")] == 1.0
    assert x[names.index("has_verifier_score")] == 0.0 and x[names.index("tool_used")] == 1.0
    assert x[names.index("arm=cache/tool")] == 1.0 and x[names.index("prior_p")] == 0.8


def test_fusion_learns_and_calibrates(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    xs, ys = [], []
    for _ in range(600):
        good = rng.random() < 0.6
        sig = {"prob_mean": rng.normal(0.9 if good else 0.6, 0.08), "hedge_score": 0.0 if good else rng.random()}
        xs.append(signal_vector(sig, "T2", 0.6))
        ys.append(float(good))
    x, y = np.stack(xs), np.array(ys)
    m = FusionModel.fit(x[:400], y[:400])
    p = m.predict(x[400:])
    assert ece(p, y[400:]) < 0.1
    assert p[y[400:] == 1].mean() > p[y[400:] == 0].mean() + 0.3
    m.save(tmp_path / "r.pkl")
    assert np.allclose(FusionModel.load(tmp_path / "r.pkl").predict(x[400:]), p)
    assert sum(b["n"] for b in reliability_curve(p, y[400:])) == 200


def test_ece_perfect_and_bad() -> None:
    y = np.array([0, 1] * 50, dtype=float)
    assert ece(np.full(100, 0.5), y) == 0.0
    assert ece(np.full(100, 0.95), y) > 0.4
