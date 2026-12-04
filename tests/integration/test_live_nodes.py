"""Live node checks (Gemini + Ollama). Run with ``make test-all``."""

from __future__ import annotations

import pytest

from justenough.core.config import load_settings
from justenough.core.pricing import PricingTable
from justenough.executor.meter import Meter
from justenough.nodes.base import NodeContext
from justenough.nodes.verifier import VerifierNode
from justenough.providers.registry import ModelRouter

pytestmark = pytest.mark.integration

CASES = [("What is 12 * 12?", "144", "correct"), ("What is the capital of Australia?", "Sydney", "incorrect")]


async def test_verifier_returns_valid_json_and_sensible_verdicts() -> None:
    s = load_settings()
    router = ModelRouter.from_settings(s)
    meter = Meter(PricingTable.from_file(s.resolve_path(s.pricing_file)))
    node = VerifierNode(router)
    try:
        for q, a, expected in CASES:
            res = await node.run(NodeContext.standalone(q, meter, inputs={"draft": a}))
            assert res.ok, res.error
            assert res.signals["verifier_parse_fail"] == 0.0
            assert res.output.verdict == expected
    finally:
        await router.aclose()
