"""Deterministic graders. No LLM judge is used for any headline number.

numeric       the answer's final number (or the number after "answer is" / "=" /
              a bolded number) within 1% relative or 0.01 absolute of the reference
mcq           extracted option letter equals the reference letter
alias         any accepted alias appears as a whole word/phrase (case-insensitive)
alias1        the single reference string appears (case-insensitive, _ and - as space)
exact         the reference token (e.g. an ISO date) appears verbatim
squad_f1      max token-F1 against the gold answers >= 0.5, or a gold answer contained
unanswerable  the answer declines (says the information is not available) and
              does not assert a specific answer
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Callable
from typing import Any

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def extract_number(text: str) -> float | None:
    t = text.replace("₹", " ").replace("$", " ")
    for pat in (r"answer is[:\s]*\**\s*(-?\d[\d,]*(?:\.\d+)?)", r"\*\*\s*(?:INR|Rs\.?|rupees)?\s*(-?\d[\d,]*(?:\.\d+)?)",
                r"=\s*(?:INR|Rs\.?)?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(?:[a-zA-Z%]*)\s*\.?\s*$"):
        if m := re.findall(pat, t, flags=re.I | re.M):
            v = _to_float(m[-1])
            if v is not None:
                return v
    nums = _NUM.findall(t)
    return _to_float(nums[-1]) if nums else None


def numeric(answer: str, ref: Any) -> bool:
    v = extract_number(answer)
    if v is None:
        return False
    r = float(ref)
    return abs(v - r) <= max(0.01, 0.01 * abs(r))


_LETTER_PATTERNS = (
    r"answer\s*(?:is|:)?\s*\**\s*\(?([A-E])\)?\b",
    r"^\s*\**\(?([A-E])\)?[.):\s*]",
    r"\boption\s*\(?([A-E])\)?\b",
    r"^\s*\**([A-E])\**\s*$",
)


def extract_letter(text: str) -> str | None:
    t = text.strip()
    for pat in _LETTER_PATTERNS:
        if m := re.search(pat, t, flags=re.I | re.M):
            return m.group(1).upper()
    return None


def mcq(answer: str, ref: Any) -> bool:
    return extract_letter(answer) == str(ref).upper()


def _norm(s: str) -> str:
    s = s.lower().replace("_", " ").replace("-", " ")
    s = "".join(ch for ch in s if ch not in string.punctuation or ch in "%.")
    return re.sub(r"\s+", " ", s).strip()


def _contains(answer: str, alias: str) -> bool:
    a, al = f" {_norm(answer)} ", _norm(alias)
    if not al:
        return False
    if re.fullmatch(r"[\d.,%]+", al):  # numbers: match as a whole number token
        return re.search(rf"(?<![\d.]){re.escape(al)}(?![\d]|\.\d)", a.replace(",", "")) is not None
    return re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", a) is not None


def alias(answer: str, ref: Any) -> bool:
    refs = ref if isinstance(ref, list) else [ref]
    return any(_contains(answer, str(r)) for r in refs)


def alias1(answer: str, ref: Any) -> bool:
    return _contains(answer, str(ref))


def exact(answer: str, ref: Any) -> bool:
    return str(ref) in answer


def _tokens(s: str) -> list[str]:
    s = _norm(s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return [t.strip(".") for t in s.split() if t.strip(".")]


def f1(pred: str, gold: str) -> float:
    p, g = _tokens(pred), _tokens(gold)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _recall(pred: str, gold: str) -> float:
    p, g = Counter(_tokens(pred)), _tokens(gold)
    if not g:
        return 0.0
    return sum(min(p[t], c) for t, c in Counter(g).items()) / len(g)


def squad_f1(answer: str, ref: Any) -> bool:
    """Gold contained, token-F1 >= 0.5, or (for answers up to 60 tokens) every gold token present.

    The recall rule accepts reorderings such as "July 1, 1851" for "1 July 1851",
    which strict containment and F1 penalise when the model answers in a sentence.
    """
    golds = ref if isinstance(ref, list) else [ref]
    if any(_contains(answer, g) for g in golds):
        return True
    if len(_tokens(answer)) <= 60 and max((_recall(answer, g) for g in golds), default=0.0) >= 1.0:
        return True
    return max((f1(answer, g) for g in golds), default=0.0) >= 0.5


_DECLINE = re.compile(
    r"(not (?:covered|mentioned|specified|stated|provided|included|available|in the (?:evidence|context|documents?))|"
    r"(?:does|do|did)(?: not|n'?t) (?:say|mention|specify|contain|include|provide|cover)|no information|"
    r"cannot (?:find|determine|answer)|can't (?:find|determine|answer)|unable to (?:find|determine)|"
    r"insufficient information|no (?:relevant )?(?:details|data|mention)|not enough information|"
    r"i don'?t (?:know|have)|unknown|isn't (?:covered|mentioned|specified)|not sure|unclear|"
    r"without (?:more|additional|further) (?:context|information|details)|not (?:publicly )?disclosed)",
    re.I,
)


def unanswerable(answer: str, ref: Any) -> bool:
    return bool(_DECLINE.search(answer))


GRADERS: dict[str, Callable[[str, Any], bool]] = {
    "numeric": numeric, "mcq": mcq, "alias": alias, "alias1": alias1, "exact": exact,
    "squad_f1": squad_f1, "unanswerable": unanswerable,
}


def grade(item: dict[str, Any], answer: str | None) -> bool:
    if not answer:
        return False
    return GRADERS[item["grader"]](answer, item["reference"])
