"""Persistent response cache for reproducible, resumable benchmark runs.

Every model call made through a ``ModelRouter`` with a cache attached is keyed
by (provider, model, messages incl. image hashes, generation parameters,
salt) and stored in SQLite. A rerun replays the stored response, including
its original token counts and measured latency, so cost and latency figures
in reports come from the real call, while reruns cost nothing.

The ``salt`` separates intentionally repeated calls (self-consistency
samples). The cache is for the benchmark harness; the live gateway does not
use it (it has the conservative semantic cache instead).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from justenough.core.types import GenResult, Msg, TokenLogprob


def cache_key(provider: str, messages: list[Msg], params: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(provider.encode())
    for m in messages:
        h.update(m.role.encode() + b"\x00" + m.content.encode() + b"\x00")
        for img in m.images:
            h.update(hashlib.sha256(img.data).digest())
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    return h.hexdigest()


class ResponseCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, provider TEXT, model TEXT, "
            "result_json TEXT NOT NULL, created REAL NOT NULL)"
        )
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: str) -> GenResult | None:
        with self._lock:
            row = self._con.execute("SELECT result_json FROM responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        d = json.loads(row[0])
        lps = [TokenLogprob(**t) for t in d.pop("logprobs")] if d.get("logprobs") else None
        d.pop("logprobs", None)
        res = GenResult(**d, logprobs=lps)
        res.raw = {**(res.raw or {}), "cached": True}
        return res

    def put(self, key: str, res: GenResult) -> None:
        d = asdict(res)
        d["raw"] = None
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?)",
                (key, res.provider, res.model, json.dumps(d), time.time()),
            )
            self._con.commit()

    def close(self) -> None:
        self._con.close()
