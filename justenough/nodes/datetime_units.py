"""``datetime_units``: deterministic date arithmetic and unit conversion.

Handles the phrasings the benchmark and demo actually use:

* ``days between 2026-01-15 and 2026-03-01``
* ``what date is 45 days after 2026-11-20`` / ``90 days before ...``
* ``what weekday is 2027-02-14``
* ``convert 14:30 from Asia/Kolkata to America/New_York``
* ``convert 5 miles to km`` / ``72 fahrenheit in celsius``

A structured ``op`` input (from an extractor) bypasses the regex layer.
Dates are parsed with ``dateutil``; time zones with ``zoneinfo``; units with
``pint``. The ``today`` reference is injectable so results are reproducible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dateutil import parser as dparser

from justenough.core.types import NodeSpec
from justenough.nodes.base import Node, NodeContext

_DATE = r"(\d{4}-\d{2}-\d{2}|\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{1,2},?\s+\d{4}|today)"


class DateUnitsError(ValueError):
    pass


@dataclass(slots=True)
class DUResult:
    op: str
    value: Any
    text: str


@lru_cache(maxsize=1)
def _ureg() -> Any:
    import pint

    return pint.UnitRegistry(autoconvert_offset_to_baseunit=True)


def _d(s: str, today: date) -> date:
    if s.strip().lower() == "today":
        return today
    try:
        return dparser.parse(s, dayfirst=False).date()
    except (ValueError, OverflowError) as exc:
        raise DateUnitsError(f"cannot parse date {s!r}") from exc


def days_between(a: date, b: date) -> int:
    return abs((b - a).days)


def shift(d: date, days: int) -> date:
    return d + timedelta(days=days)


def convert_tz(time_str: str, src: str, dst: str, on: date) -> datetime:
    try:
        src_tz, dst_tz = ZoneInfo(src), ZoneInfo(dst)
    except ZoneInfoNotFoundError as exc:
        raise DateUnitsError(f"unknown time zone: {exc}") from exc
    t = dparser.parse(time_str).time()
    return datetime.combine(on, t, tzinfo=src_tz).astimezone(dst_tz)


_UNIT_ALIASES = {"celsius": "degC", "fahrenheit": "degF", "kelvin": "kelvin", "°c": "degC", "°f": "degF"}


def convert_units(value: float, src: str, dst: str) -> float:
    ureg = _ureg()
    s, d = _UNIT_ALIASES.get(src.lower(), src), _UNIT_ALIASES.get(dst.lower(), dst)
    try:
        q = ureg.Quantity(value, s).to(d)
    except Exception as exc:  # pint raises several error types
        raise DateUnitsError(f"cannot convert {src} to {dst}: {exc}") from exc
    return float(q.magnitude)


def solve(text: str, today: date | None = None) -> DUResult:
    today = today or date.today()
    t = text.strip().rstrip("?.").lower()

    if m := re.search(rf"(?:days?|how many days)\s+(?:are\s+)?(?:between|from)\s+{_DATE}\s+(?:and|to|until)\s+{_DATE}", t):
        n = days_between(_d(m.group(1), today), _d(m.group(2), today))
        return DUResult("days_between", n, f"{n} days")
    if m := re.search(rf"(\d+)\s+(day|week)s?\s+(after|before|from)\s+{_DATE}", t):
        n = int(m.group(1)) * (7 if m.group(2) == "week" else 1)
        sign = -1 if m.group(3) == "before" else 1
        d = shift(_d(m.group(4), today), sign * n)
        return DUResult("shift", d.isoformat(), f"{d.isoformat()} ({d.strftime('%A')})")
    if m := re.search(rf"(?:weekday|day of the week|what day)\b.*?{_DATE}", t):
        d = _d(m.group(1), today)
        return DUResult("weekday", d.strftime("%A"), d.strftime("%A"))
    if m := re.search(r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s+(?:from\s+)?([a-z_]+/[a-z_]+)\s+(?:to|in)\s+([a-z_]+/[a-z_]+)", t):
        src = "/".join(p.title() for p in m.group(2).split("/"))
        dst = "/".join(p.title() for p in m.group(3).split("/"))
        dt = convert_tz(m.group(1), src, dst, today)
        return DUResult("tz", dt.isoformat(), dt.strftime("%H:%M %Z"))
    if m := re.search(r"(-?\d+(?:\.\d+)?)\s*([a-z°/ ]+?)\s+(?:to|in|into)\s+([a-z°/ ]+)$", t):
        v = convert_units(float(m.group(1)), m.group(2).strip(), m.group(3).strip())
        return DUResult("units", v, f"{v:,.4f}".rstrip("0").rstrip(".") + f" {m.group(3).strip()}")
    raise DateUnitsError("no date or unit operation recognised")


class DateUnitsNode(Node):
    def __init__(self, spec: NodeSpec | None = None, today: date | None = None) -> None:
        super().__init__(spec or NodeSpec(name="datetime_units", kind="tool", outputs=("tool_result",)))
        self.today = today

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        res = solve(ctx.inp("expression") or ctx.request.text, self.today)
        m.record(res, tool_check=1.0)


if __name__ == "__main__":  # pragma: no cover
    import sys

    print(solve(" ".join(sys.argv[1:])))
