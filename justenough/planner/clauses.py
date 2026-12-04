"""Rule-based clause splitter for compound questions.

"What's the restocking fee on a 32,000 rupee washing machine, and what is
18% GST on 4,500?" becomes a knowledge clause (for retrieval) and an
arithmetic clause (for the calculator), which run as parallel branches.

Triggered by the planner only when both ``info_dependency`` and ``tool``
exceed 0.6. A clause counts as arithmetic when it contains a number and an
operator word or symbol; everything else is a knowledge clause.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SPLIT = re.compile(
    r"\s*(?:[;?]\s+|\.\s+(?=[A-Z])|,?\s+and\s+(?=(?:what|how|is|can|does|also|then|calculate|compute)\b)|,?\s+also\s+)",
    re.I,
)
_OPS = r"(%|\bof\b|[+\-*/^]|\bplus\b|\bminus\b|\btimes\b|\bdivided\b|\bsquared\b|\bgst\b|\btax\b)"
_ARITH = re.compile(rf"\d.*{_OPS}|{_OPS}\s*[\d(]", re.I)


@dataclass(slots=True)
class ClauseSplit:
    knowledge: list[str]
    arithmetic: list[str]

    @property
    def compound(self) -> bool:
        return bool(self.knowledge) and bool(self.arithmetic)


def split(text: str) -> ClauseSplit:
    parts = [p.strip(" ,.?") for p in _SPLIT.split(text) if p and p.strip(" ,.?")]
    know: list[str] = []
    arith: list[str] = []
    for p in parts:
        (arith if _ARITH.search(p) else know).append(p)
    return ClauseSplit(know, arith)
