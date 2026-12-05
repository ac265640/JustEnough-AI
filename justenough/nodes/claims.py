"""``claim_check``: are the answer's factual claims supported by the evidence?

1. Split the answer into atomic claims. Sentence splitting is the default
   (deterministic, free); ``use_llm_split`` asks the S model for a JSON list.
2. For each claim, run NLI against every evidence chunk with a local
   DeBERTa-v3 MNLI cross-encoder and keep the maximum entailment probability.
   Chunks, not whole documents, are scored because NLI truncates at 512 tokens.
3. Report supported / total, per-claim scores and the failing claims, which
   the diagnoser hands to the repair step.

A claim is supported when P(entail) >= 0.5 and contradicted when
P(contradiction) >= 0.5 on its best-matching chunk.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from justenough.core.types import Msg, NodeSpec
from justenough.nodes.base import Node, NodeContext
from justenough.nodes.embed import TORCH_LOCK, run_local

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
SUPPORT_T = 0.5


@lru_cache(maxsize=1)
def get_nli() -> Any:
    import os

    from justenough.nodes.onnx_models import get_onnx_nli, get_remote_nli, use_onnx

    if url := os.environ.get("JE_NLI_URL"):
        return get_remote_nli(url)
    if use_onnx():
        return get_onnx_nli()
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(NLI_MODEL, device="cpu")
    labels = {v.lower(): int(k) for k, v in model.model.config.id2label.items()}
    return model, labels


_CITE = re.compile(r"\s*\[\d+\]")


def split_claims(text: str, max_claims: int = 8) -> list[str]:
    text = _CITE.sub("", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+|;\s+", text)
    claims = [p.strip(" -*•") for p in parts]
    claims = [c for c in claims if len(c.split()) >= 4 and not c.endswith("?")]
    return claims[:max_claims]


@dataclass(slots=True)
class ClaimScore:
    claim: str
    entail: float
    contradict: float
    best_chunk: str | None

    @property
    def supported(self) -> bool:
        return self.entail >= SUPPORT_T


@dataclass(slots=True)
class ClaimReport:
    claims: list[ClaimScore] = field(default_factory=list)

    @property
    def failing(self) -> list[str]:
        return [c.claim for c in self.claims if not c.supported]

    def signals(self) -> dict[str, float]:
        if not self.claims:
            return {"claim_count": 0.0}
        ent = [c.entail for c in self.claims]
        return {
            "claim_count": float(len(self.claims)),
            "claim_support_ratio": sum(c.supported for c in self.claims) / len(self.claims),
            "min_claim_support": min(ent),
            "max_contradiction": max(c.contradict for c in self.claims),
        }


def score_claims(claims: list[str], chunks: list[tuple[str, str]]) -> ClaimReport:
    """``chunks`` is a list of (chunk_id, text)."""
    if not claims or not chunks:
        return ClaimReport([ClaimScore(c, 0.0, 0.0, None) for c in claims])
    model, labels = get_nli()
    pairs = [(ch_text, claim) for claim in claims for _, ch_text in chunks]
    with TORCH_LOCK:
        logits = np.asarray(model.predict(pairs, apply_softmax=False, show_progress_bar=False), dtype=np.float64)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs = probs.reshape(len(claims), len(chunks), -1)
    e_i, c_i = labels["entailment"], labels["contradiction"]
    out = []
    for i, claim in enumerate(claims):
        j = int(np.argmax(probs[i, :, e_i]))
        out.append(ClaimScore(claim, float(probs[i, j, e_i]), float(probs[i, :, c_i].max()), chunks[j][0]))
    return ClaimReport(out)


class ClaimCheckNode(Node):
    """Inputs: ``draft`` (answer), ``evidence`` (Retrieval)."""

    def __init__(self, router: Any = None, use_llm_split: bool = False, spec: NodeSpec | None = None) -> None:
        super().__init__(spec or NodeSpec(name="claim_check", kind="claim_check", model=NLI_MODEL, outputs=("claims",)))
        self.router, self.use_llm_split = router, use_llm_split

    async def _claims(self, text: str) -> list[str]:
        if self.use_llm_split and self.router is not None:
            gen = await self.router.call(
                "S",
                [Msg("system", 'List the atomic factual claims in the text as JSON: {"claims": ["..."]}'), Msg("user", text)],
                json_mode=True,
                max_tokens=256,
            )
            try:
                claims = [str(c) for c in json.loads(gen.text).get("claims", [])]
                if claims:
                    return claims[:8]
            except (json.JSONDecodeError, AttributeError):
                pass
        return split_claims(text)

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        ev = ctx.inp("evidence")
        chunks = [(e.chunk.id, e.chunk.text) for e in ev.evidence] if ev is not None else []
        claims = await self._claims(ctx.inp("draft", ""))
        # NLI is CPU-bound; run it off the event loop so parallel siblings keep moving.
        report = await run_local(score_claims, claims, chunks)
        m.record(report, **report.signals())
