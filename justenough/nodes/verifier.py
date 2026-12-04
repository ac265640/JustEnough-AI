"""``verifier``: a model from a different family judges an answer.

Self-verification shares the generator's blind spots, so the verifier role is
pinned to another model family (Gemma, with a local Llama fallback). Output
is strict JSON::

    {"verdict": "correct|incorrect|unsure",
     "reason_category": "factual|reasoning|arithmetic|format|unsupported|other",
     "confidence": 0.0-1.0,
     "explanation": "..."}

Invalid JSON is retried once with a reminder; a second failure yields
``unsure`` with ``verifier_parse_fail = 1`` rather than an exception.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from justenough.core.types import Msg, NodeSpec
from justenough.nodes.base import Node, NodeContext
from justenough.providers.registry import ModelRouter

VERDICTS = ("correct", "incorrect", "unsure")
CATEGORIES = ("factual", "reasoning", "arithmetic", "format", "unsupported", "other", "none")

PROMPT = """You are a strict answer checker. Decide whether the ANSWER correctly and completely
answers the QUESTION{ev_hint}. Check facts, arithmetic and reasoning. Do not reward length.

{evidence}QUESTION: {question}

ANSWER: {answer}

Reply with JSON only, no prose:
{{"verdict": "correct" | "incorrect" | "unsure",
 "reason_category": "factual" | "reasoning" | "arithmetic" | "format" | "unsupported" | "other" | "none",
 "confidence": <number between 0 and 1>,
 "explanation": "<one sentence>"}}"""


@dataclass(slots=True)
class Verdict:
    verdict: str
    reason_category: str
    confidence: float
    explanation: str
    parse_fail: bool = False

    @property
    def score(self) -> float:
        """Signed score in [0, 1]: P(correct) as the verifier sees it."""
        if self.verdict == "correct":
            return 0.5 + 0.5 * self.confidence
        if self.verdict == "incorrect":
            return 0.5 - 0.5 * self.confidence
        return 0.5


def parse_verdict(raw: str) -> Verdict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("no JSON object")
    obj = json.loads(m.group(0))
    v = str(obj.get("verdict", "")).lower().strip()
    if v not in VERDICTS:
        raise ValueError(f"bad verdict {v!r}")
    cat = str(obj.get("reason_category", "other")).lower().strip()
    conf = float(obj.get("confidence", 0.5))
    return Verdict(v, cat if cat in CATEGORIES else "other", min(max(conf, 0.0), 1.0), str(obj.get("explanation", ""))[:400])


class VerifierNode(Node):
    """Inputs: ``draft`` (answer text) and optional ``evidence`` (Retrieval)."""

    def __init__(self, router: ModelRouter, role: str = "verifier", spec: NodeSpec | None = None) -> None:
        r = router.role(role)
        super().__init__(
            spec or NodeSpec(name="verifier", kind="verifier", role=role, provider=r.provider.name, model=r.model, local=r.local)
        )
        self.router, self.role = router, role

    def _prompt(self, ctx: NodeContext) -> str:
        ev = ctx.inp("evidence")
        return PROMPT.format(
            ev_hint=" using the EVIDENCE where relevant" if ev else "",
            evidence=f"EVIDENCE:\n{ev.context_block()}\n\n" if ev else "",
            question=ctx.request.text,
            answer=ctx.inp("draft", ""),
        )

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        msgs = [Msg("user", self._prompt(ctx))]
        verdict: Verdict | None = None
        gen = None
        for attempt in range(2):
            served, gen = await self.router.call_with_failover(
                self.role, msgs, allow_cloud=ctx.policy.allow_cloud, temperature=0.0
            )
            m.local = self.router.role(served).local
            try:
                verdict = parse_verdict(gen.text)
                break
            except (ValueError, json.JSONDecodeError):
                msgs = [*msgs, Msg("assistant", gen.text), Msg("user", "That was not valid JSON. Reply with the JSON object only.")]
                if attempt == 1:
                    verdict = Verdict("unsure", "other", 0.0, "unparseable verifier output", parse_fail=True)
        assert gen is not None and verdict is not None
        m.record_gen(gen, output=verdict)
        m.result.signals.update(
            verifier_score=verdict.score,
            verifier_correct=1.0 if verdict.verdict == "correct" else 0.0,
            verifier_incorrect=1.0 if verdict.verdict == "incorrect" else 0.0,
            verifier_parse_fail=1.0 if verdict.parse_fail else 0.0,
        )
