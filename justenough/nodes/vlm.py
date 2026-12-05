"""``vlm``: extract structured information from images (invoices, labels, receipts).

The cloud VLM role is asked for strict JSON: a caption, OCR'd key fields and a
self-reported confidence per field. Output is validated locally: dates must
parse and amounts must be numbers, and the share of fields that validate
becomes the ``vlm_valid_ratio`` signal alongside ``vlm_conf``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from dateutil import parser as dparser

from justenough.core.types import Msg, NodeSpec
from justenough.nodes.base import Node, NodeContext
from justenough.providers.registry import ModelRouter

PROMPT = """Extract the information in this image that is needed to answer the question.
Question: {question}

Reply with JSON only:
{{"caption": "<one sentence>",
 "fields": {{"<name>": {{"value": "<text>", "type": "text|date|amount|number", "confidence": <0-1>}}}},
 "ocr_text": "<all legible text, max 800 chars>"}}"""


def validate_fields(fields: dict[str, Any]) -> tuple[float, float]:
    """Return (mean confidence, share of fields whose value matches its type)."""
    if not fields:
        return 0.0, 0.0
    ok, confs = 0, []
    for f in fields.values():
        if not isinstance(f, dict):
            continue
        confs.append(float(f.get("confidence", 0.5)))
        v, t = str(f.get("value", "")), f.get("type", "text")
        try:
            if t == "date":
                dparser.parse(v)
            elif t in ("amount", "number"):
                float(re.sub(r"[^\d.\-]", "", v) or "x")
            ok += 1
        except (ValueError, OverflowError):
            pass
    return (sum(confs) / len(confs) if confs else 0.0), ok / max(len(fields), 1)


def summarise(obj: dict[str, Any]) -> str:
    lines = [obj.get("caption", "")]
    for k, f in (obj.get("fields") or {}).items():
        if isinstance(f, dict):
            lines.append(f"- {k}: {f.get('value')}")
    if obj.get("ocr_text"):
        lines.append(f"Text: {obj['ocr_text']}")
    return "\n".join(x for x in lines if x)


class VLMNode(Node):
    def __init__(self, router: ModelRouter, role: str = "vlm", spec: NodeSpec | None = None) -> None:
        r = router.role(role)
        super().__init__(
            spec or NodeSpec(name="vlm", kind="vision", inputs=("image", "text"), outputs=("vision",), role=role,
                             provider=r.provider.name, model=r.model, local=r.local)
        )
        self.router, self.role = router, role

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        if not ctx.request.images:
            raise ValueError("vlm node needs at least one image")
        msg = Msg("user", PROMPT.format(question=ctx.request.text), images=ctx.request.images)
        _, gen = await self.router.call_with_failover(self.role, [msg], allow_cloud=ctx.policy.allow_cloud, json_mode=True,
                                                    budget_ms=ctx.budget_ms)
        try:
            raw = re.search(r"\{.*\}", gen.text, re.S)
            obj = json.loads(raw.group(0)) if raw else {}
        except json.JSONDecodeError:
            obj = {}
        conf, valid = validate_fields(obj.get("fields") or {})
        m.record_gen(gen, output=summarise(obj) if obj else gen.text)
        m.result.signals.update(vlm_conf=conf, vlm_valid_ratio=valid, vlm_parse_ok=1.0 if obj else 0.0)
