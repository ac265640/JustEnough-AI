from __future__ import annotations

from bench.run_baselines import heuristic_template, plan_for


def item(text: str, kb: str | None = None, image: str | None = None) -> dict:
    return {"input": {"text": text, "image": image}, "kb": kb}


def test_heuristic_router() -> None:
    assert heuristic_template(item("What is the status of order ORD-10423?")) == "T1db"
    assert heuristic_template(item("How many days between 2026-01-01 and 2026-03-01?")) == "T1d"
    assert heuristic_template(item("What is 18% GST on 4500?")) == "T1"
    assert heuristic_template(item("How long is the warranty?", kb="support")) == "T4"
    assert heuristic_template(item("Capital of France?")) == "T2"
    assert heuristic_template(item("Explain in detail why the sky appears blue during the day and turns red and orange at sunset over the ocean.")) == "T3"


def test_fixed_max_plans() -> None:
    assert plan_for("Fixed-Max", item("q", kb="support")) == ("T8", ())
    assert plan_for("Fixed-Max", item("q")) == ("T7", ("+verify",))
    assert plan_for("Fixed-Max-Local", item("q")) == ("T3", ())
