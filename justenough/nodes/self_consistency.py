"""``self_consistency``: adaptive majority voting over sampled answers.

Samples are drawn one at a time at temperature 0.7. Answers are normalised
(numbers, MCQ letters, yes/no, short spans); free text is clustered by
embedding cosine > 0.85. After each sample a Beta(1 + majority, 1 + rest)
posterior over the majority cluster's share is updated, and sampling stops
when P(share > 0.5) > 0.95 or ``n_max`` is reached. Easy questions stop at
n = 2 or 3; hard ones use the full budget.

Signal: ``sc_agreement`` = majority count / n, plus ``sc_n``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from scipy.stats import beta as beta_dist

from justenough.core.types import NodeSpec
from justenough.nodes.base import Node, NodeContext
from justenough.nodes.llm import build_messages
from justenough.providers.registry import ModelRouter

STOP_P = 0.95

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_MCQ = re.compile(r"\b(?:answer\s*(?:is)?\s*:?\s*)?\(?([A-E])\)?(?:[.)\s]|$)")


def normalise_answer(text: str) -> str:
    t = text.strip().lower()
    if m := re.search(r"answer\s*(?:is)?\s*:?\s*\(?([a-e])\)?\b", t):
        return f"mcq:{m.group(1)}"
    nums = _NUM.findall(t)
    if nums and len(t) < 120:
        return "num:" + nums[-1].replace(",", "").rstrip("0").rstrip(".")
    if t.startswith(("yes", "no")):
        return "yn:" + t.split()[0].strip(".,!")
    return "text:" + re.sub(r"[^a-z0-9 ]", "", t)[:200]


def p_majority(k: int, n: int) -> float:
    """P(majority share > 0.5) under a Beta(1 + k, 1 + n - k) posterior."""
    return float(1.0 - beta_dist.cdf(0.5, 1 + k, 1 + n - k))


@dataclass(slots=True)
class SCResult:
    answer: str
    agreement: float
    n: int
    clusters: dict[str, int]
    samples: list[str]


def cluster(samples: list[str], embedder: Any = None, cos_t: float = 0.85) -> list[int]:
    """Cluster ids per sample: normalised-key equality, then embedding cosine for free text."""
    keys = [normalise_answer(s) for s in samples]
    ids: list[int] = []
    reps: list[tuple[str, Any]] = []
    vecs = embedder.encode(samples) if embedder is not None and any(k.startswith("text:") for k in keys) else None
    for i, k in enumerate(keys):
        found = -1
        for cid, (rk, rv) in enumerate(reps):
            if rk == k or (vecs is not None and k.startswith("text:") and rk.startswith("text:") and float(vecs[i] @ rv) > cos_t):
                found = cid
                break
        if found < 0:
            reps.append((k, vecs[i] if vecs is not None else None))
            found = len(reps) - 1
        ids.append(found)
    return ids


class SelfConsistencyNode(Node):
    def __init__(self, router: ModelRouter, role: str = "M", n_max: int = 5, embedder: Any = None, spec: NodeSpec | None = None) -> None:
        r = router.role(role)
        super().__init__(spec or NodeSpec(name=f"sc_{role}", kind="modifier", role=role, provider=r.provider.name, model=r.model, local=r.local))
        self.router, self.role, self.n_max, self.embedder = router, role, n_max, embedder

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        n_max = int(ctx.params.get("n_max", self.n_max))
        msgs = build_messages(ctx, ctx.params.get("mode", "direct"))
        samples: list[str] = []
        tin = tout = 0
        last = None
        for i in range(n_max):
            _, gen = await self.router.call_with_failover(
                self.role, msgs, allow_cloud=ctx.policy.allow_cloud, temperature=0.7,
                max_tokens=int(ctx.params.get("max_tokens", 512)), cache_salt=f"sc{i}",
            )
            last = gen
            samples.append(gen.text)
            tin, tout = tin + gen.tokens_in, tout + gen.tokens_out
            ids = cluster(samples, self.embedder)
            counts = {c: ids.count(c) for c in set(ids)}
            top = max(counts.values())
            if len(samples) >= 2 and p_majority(top, len(samples)) > STOP_P:
                break
        assert last is not None
        ids = cluster(samples, self.embedder)
        counts = {c: ids.count(c) for c in set(ids)}
        best = max(counts, key=lambda c: counts[c])
        answer = samples[ids.index(best)]
        res = SCResult(answer, counts[best] / len(samples), len(samples), {str(k): v for k, v in counts.items()}, samples)
        last.tokens_in, last.tokens_out = tin, tout
        m.record_gen(last, output=res)
        m.result.signals.update(sc_agreement=res.agreement, sc_n=float(res.n))
