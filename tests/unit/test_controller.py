"""Runtime controller: LTT gate, diagnoser, marginal-compute repair selection."""

from __future__ import annotations

import numpy as np

from justenough.controller.controller import MarginalCompute, gate_for
from justenough.controller.diagnoser import Repair, diagnose
from justenough.controller.gate import GateFit, binomial_p_value, fit_gate
from justenough.core.policy import InferencePolicy
from justenough.core.types import NeedVector, PrivacyLevel, Request
from justenough.estimator.model import Estimate
from justenough.estimator.privacy import PrivacyFinding
from tests.unit.test_optimizer import compiler


def test_binomial_p_value() -> None:
    assert binomial_p_value(0, 0, 0.1) == 1.0
    assert binomial_p_value(0, 50, 0.1) < 0.01  # 0 errors in 50 is strong evidence risk < 10%
    assert binomial_p_value(10, 50, 0.1) > 0.5


def test_ltt_gate_controls_risk_on_fresh_data() -> None:
    rng = np.random.default_rng(3)

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        p = rng.random(n)
        return p, rng.random(n) < p  # perfectly calibrated scores

    p, y = draw(2000)
    g = fit_gate(p, y, alpha=0.1, delta=0.1)
    assert g.certified and 0.5 < g.tau < 1.0
    p2, y2 = draw(20000)
    acc = p2 >= g.tau
    assert (~y2[acc]).mean() <= 0.1 + 0.01
    small = fit_gate(p[:20], y[:20], alpha=0.01)
    assert not small.certified and not small.accept(0.999)


def test_gate_for_never_looser() -> None:
    gates = {a: GateFit(a, 0.1, t, 100, 1, 0.01, True) for a, t in ((0.05, 0.9), (0.1, 0.8), (0.2, 0.6))}
    assert gate_for(gates, 0.1).tau == 0.8  # type: ignore[union-attr]
    assert gate_for(gates, 0.15).tau == 0.8  # type: ignore[union-attr]
    assert gate_for(gates, 0.01).tau == 0.9  # type: ignore[union-attr]


def test_diagnoser_maps_signals_to_targeted_repairs() -> None:
    n = NeedVector()
    assert diagnose("T2", {"truncated": 1.0}, n, has_kb=False).label == "truncated"
    assert diagnose("T4", {"claim_support_ratio": 0.2}, n, has_kb=True).repairs[0].kind == "partial"
    assert diagnose("T4", {"retrieve.top1_score": 0.1}, n, has_kb=True).label == "weak_evidence"
    assert diagnose("T3", {}, n, has_kb=True).repairs[0].route == "T4"
    d = diagnose("T2", {}, NeedVector(reasoning=0.8, tool_type="calc"), has_kb=False)
    assert d.label == "reasoning" and d.repairs[0].route == "T1"
    assert diagnose("T1", {}, n, has_kb=False, tool_failed=True).label == "tool_failure"
    assert diagnose("T8", {}, n, has_kb=False).repairs == []


def test_marginal_compute_stops_when_not_worth_it() -> None:
    est = Estimate(NeedVector(), {"T3": 0.9, "T5": 0.92, "T7": 0.95}, PrivacyFinding(PrivacyLevel.PUBLIC))
    mco = MarginalCompute(compiler())
    pol = InferencePolicy(name="b")
    worth = mco.choose(mco.price([Repair("T3", "regenerate", "x")], est, 0.3, Request(text="q"), pol, 0.0, 0.0))
    assert worth is not None and worth.repair.route == "T3"
    not_worth = mco.choose(mco.price([Repair("T5", "regenerate", "x")], est, 0.9, Request(text="q"), pol, 0.0, 0.0))
    assert not_worth is None
    broke = InferencePolicy(name="c", max_cost_usd=0.00005)
    assert mco.price([Repair("T3", "regenerate", "x")], est, 0.3, Request(text="q"), broke, 0.0, 0.0) == []


def test_coverage_floor_skips_tiny_strict_thresholds() -> None:
    from justenough.controller.gate import ltt_select

    # strictest: 58 accepted with 3 errors (p > delta at alpha 0.1); next: 104 accepted with 4 errors
    stats = [(0.925, 58, 3), (0.9, 104, 4), (0.875, 198, 20)]
    assert not ltt_select(stats, 0.1).certified  # the sequence stops at the first threshold
    g = ltt_select(stats, 0.1, n_total=282)  # 58 < 25% of 282: skipped by count, then 0.9 passes
    assert g.certified and g.tau == 0.9
