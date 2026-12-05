"""Privacy classifier: PII detection plus the caller's policy.

The detected class can only *tighten* the policy's privacy level, never relax
it. Detection is regex-based and deterministic (card numbers are Luhn-checked
to avoid flagging order totals); it runs in microseconds and needs no model.

=============  =============================================================
public         no PII found
internal       internal identifiers (employee ids, internal hostnames)
pii_redact     personal data that can be masked before a cloud call
               (emails, phone numbers, names after "my name is")
local_only     high-sensitivity identifiers (card numbers, Aadhaar, PAN,
               SSN, IBAN, passwords/API keys, health record numbers)
=============  =============================================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from justenough.core.types import PrivacyLevel

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)\d{3,4}[\s-]?\d{4}(?!\d)")
_NAME = re.compile(r"\bmy name is\s+[A-Z][a-z]+", re.I)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_AADHAAR = re.compile(r"(?<!\d)(?<!\d[ -])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![ -]?\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
_SECRET = re.compile(r"\b(?:password|passwd|api[_ -]?key|secret|token)\s*[:=]\s*\S+|\b(?:sk|AIza|ghp)_?[A-Za-z0-9_-]{16,}", re.I)
_MRN = re.compile(r"\b(?:MRN|patient id|medical record)\s*[:#]?\s*\w+", re.I)
_INTERNAL = re.compile(r"\b(?:EMP|E)-?\d{4,}\b|\b[\w-]+\.(?:internal|corp|local)\b")


def luhn_ok(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    s = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            x = x - 9 if x > 9 else x
        s += x
    return s % 10 == 0


_VD = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
       [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
       [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
       [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VP = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
       [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
       [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(digits: str) -> bool:
    """Aadhaar numbers carry a Verhoeff check digit."""
    c = 0
    for i, ch in enumerate(reversed([d for d in digits if d.isdigit()])):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


@dataclass(slots=True)
class PrivacyFinding:
    level: PrivacyLevel
    kinds: list[str] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)


def classify(text: str) -> PrivacyFinding:
    kinds: list[str] = []
    spans: list[tuple[int, int]] = []
    level = PrivacyLevel.PUBLIC

    def hit(kind: str, m: re.Match[str], lvl: PrivacyLevel) -> None:
        nonlocal level
        kinds.append(kind)
        spans.append(m.span())
        if lvl.rank > level.rank:
            level = lvl

    for m in _CARD.finditer(text):
        if luhn_ok(m.group()):
            hit("card_number", m, PrivacyLevel.LOCAL_ONLY)
    for pat, kind in ((_AADHAAR, "aadhaar"), (_PAN, "pan"), (_SSN, "ssn"), (_IBAN, "iban"), (_SECRET, "secret"), (_MRN, "medical_record")):
        for m in pat.finditer(text):
            if kind == "aadhaar" and not verhoeff_ok(m.group()):
                continue
            hit(kind, m, PrivacyLevel.LOCAL_ONLY)
    for pat, kind in ((_EMAIL, "email"), (_PHONE, "phone"), (_NAME, "name")):
        for m in pat.finditer(text):
            if kind == "phone" and any(s <= m.start() < e for s, e in spans):
                continue
            hit(kind, m, PrivacyLevel.PII_REDACT)
    for m in _INTERNAL.finditer(text):
        hit("internal_id", m, PrivacyLevel.INTERNAL)
    return PrivacyFinding(level, kinds, spans)


def effective_privacy(policy_level: PrivacyLevel, text: str) -> tuple[PrivacyLevel, PrivacyFinding]:
    """The stricter of the caller's level and what the text contains."""
    f = classify(text)
    return (f.level if f.level.rank > policy_level.rank else policy_level), f


def redact(text: str, finding: PrivacyFinding | None = None) -> str:
    f = finding or classify(text)
    out = text
    for s, e in sorted(set(f.spans), reverse=True):
        out = out[:s] + "[REDACTED]" + out[e:]
    return out
