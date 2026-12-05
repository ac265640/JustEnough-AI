"""Cheap, interpretable request features (no model calls, well under 1 ms).

Each feature is a named float so LightGBM contributions can be shown to a
person as "why this route" without any post-processing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_OPS = re.compile(r"\d\s*[-+*/x\u00d7^]\s*\(?\d|\(\s*\d")
_PCT = re.compile(r"\d\s*%|\bpercent\b|\bgst\b|\binterest\b|\bemi\b|\bdiscount\b|\btax\b", re.I)
_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b(?:days? (?:between|until|after|before|from)|weekday|day of the week|"
    r"time ?zone|utc|ist|pst|est)\b",
    re.I,
)
_UNIT = re.compile(r"\bconvert\b|\b(?:km|kilomet|mile|feet|foot|metre|meter|inch|kg|pound|lb|celsius|fahrenheit|litre|gallon)s?\b", re.I)
_RECORD = re.compile(r"\b(?:order|customer|account|ticket|invoice|sku|product)\b[^?.]{0,20}?\b[A-Z]{1,4}-?\d{3,}\b", re.I)
_REASON = re.compile(r"\b(?:why|explain|compare|prove|derive|step[- ]by[- ]step|how many|how much|if .* then|total|remaining|each)\b", re.I)
_MCQ = re.compile(r"(?:^|\n)\s*\(?[A-D][).:]\s", re.M)
_RISK = re.compile(
    r"\b(?:dose|dosage|mg|overdose|symptom|diagnos|treatment|drug|pregnan|child|allerg|refund|chargeback|fraud|"
    r"loan|kyc|tax|legal|lawsuit|liabil|penalt|compliance|surgery|emergency|interest rate|investment)\w*",
    re.I,
)
_TIME = re.compile(r"\b(?:today|now|current(?:ly)?|latest|this (?:week|month|year)|recent)\b", re.I)
_WH = re.compile(r"^\s*(?:who|what|when|where|which)\b", re.I)

FEATURE_NAMES: tuple[str, ...] = (
    "n_chars", "n_words", "n_numbers", "n_sentences", "has_ops", "has_percent", "has_date", "has_unit",
    "has_record_id", "reasoning_words", "is_mcq", "risk_words", "time_sensitive", "wh_question",
    "has_image", "has_kb", "kb_support", "kb_health", "kb_fintech", "kb_wiki",
)


@dataclass(slots=True)
class RequestView:
    """What the estimator may look at: text, whether an image is attached, which KB the preset selects."""

    text: str
    has_image: bool = False
    kb: str | None = None


def featurize(v: RequestView) -> np.ndarray:
    t = v.text
    words = t.split()
    f = [
        float(len(t)),
        float(len(words)),
        float(len(_NUM.findall(t))),
        float(max(1, len(re.findall(r"[.?!](?:\s|$)", t)))),
        float(bool(_OPS.search(t))),
        float(bool(_PCT.search(t))),
        float(bool(_DATE.search(t))),
        float(bool(_UNIT.search(t))),
        float(bool(_RECORD.search(t))),
        float(len(_REASON.findall(t))),
        float(len(_MCQ.findall(t)) >= 3),
        float(len(_RISK.findall(t))),
        float(bool(_TIME.search(t))),
        float(bool(_WH.search(t))),
        float(v.has_image),
        float(v.kb is not None),
        float(v.kb == "support"),
        float(v.kb == "health"),
        float(v.kb == "fintech"),
        float(v.kb == "wiki"),
    ]
    return np.asarray(f, dtype=np.float32)


def tool_type(v: RequestView) -> tuple[float, str | None]:
    """Rule-based tool need: (strength, tool node)."""
    t = v.text
    if _RECORD.search(t):
        return 0.9, "mock_db"
    if _DATE.search(t) or (_UNIT.search(t) and _NUM.search(t)):
        return 0.8, "datetime_units"
    if (_OPS.search(t) or _PCT.search(t)) and len(_NUM.findall(t)) >= 2:
        return 0.75, "calc"
    return 0.0, None


def risk_score(v: RequestView) -> float:
    base = {"health": 0.5, "fintech": 0.4}.get(v.kb or "", 0.0)
    return float(min(1.0, base + 0.2 * len(_RISK.findall(v.text))))
