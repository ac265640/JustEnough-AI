"""kNN outcome memory: "requests like this one succeeded with which templates?"

Stores one normalised MiniLM vector per past request plus the observed
outcome of every template run on it. A query returns, per template, a
similarity-weighted success rate with a Beta(1, 1) prior, the effective
number of neighbours behind it, and the neighbours themselves (for the
explanation drawer). Brute-force cosine over a few thousand vectors takes
well under a millisecond with NumPy, so no ANN index is needed at this scale.

The memory is append-only at runtime: each finished request with a known
outcome (feedback or shadow audit) is written back, which is one half of
the self-optimization loop (Phase 9).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

NAN = float("nan")


@dataclass(slots=True)
class Neighbour:
    item_id: str
    sim: float
    text: str
    outcomes: dict[str, float]


@dataclass(slots=True)
class KNNResult:
    rate: dict[str, float]
    support: dict[str, float]
    max_sim: float
    neighbours: list[Neighbour] = field(default_factory=list)


class KNNMemory:
    def __init__(self, templates: list[str], k: int = 12, dim: int = 384) -> None:
        self.templates = list(templates)
        self.k = k
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._out = np.zeros((0, len(templates)), dtype=np.float32)  # NaN where not observed
        self.ids: list[str] = []
        self.texts: list[str] = []
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, item_id: str, text: str, vec: np.ndarray, outcomes: dict[str, float]) -> None:
        row = np.array([[outcomes.get(t, NAN) for t in self.templates]], dtype=np.float32)
        with self._lock:
            if item_id in self.ids:
                i = self.ids.index(item_id)
                known = ~np.isnan(row[0])
                self._out[i, known] = row[0, known]
                return
            self._vecs = np.vstack([self._vecs, vec[None, :].astype(np.float32)])
            self._out = np.vstack([self._out, row])
            self.ids.append(item_id)
            self.texts.append(text)

    def add_many(self, ids: list[str], texts: list[str], vecs: np.ndarray, outcomes: list[dict[str, float]]) -> None:
        rows = np.array([[o.get(t, NAN) for t in self.templates] for o in outcomes], dtype=np.float32)
        with self._lock:
            self._vecs = np.vstack([self._vecs, vecs.astype(np.float32)])
            self._out = np.vstack([self._out, rows.reshape(len(ids), len(self.templates))])
            self.ids.extend(ids)
            self.texts.extend(texts)

    def query(self, vec: np.ndarray, exclude: str | None = None, n_explain: int = 3) -> KNNResult:
        if not self.ids:
            return KNNResult(dict.fromkeys(self.templates, 0.5), dict.fromkeys(self.templates, 0.0), 0.0)
        sims = self._vecs @ vec.astype(np.float32)
        if exclude is not None and exclude in self.ids:
            sims = sims.copy()
            sims[self.ids.index(exclude)] = -np.inf
        k = min(self.k, int(np.isfinite(sims).sum()))
        idx = np.argpartition(-sims, k - 1)[:k] if k > 0 else np.array([], dtype=int)
        idx = idx[np.argsort(-sims[idx])]
        w = np.clip(sims[idx], 0.0, None) ** 2  # sharpen towards close neighbours
        rate, support = {}, {}
        for j, t in enumerate(self.templates):
            o = self._out[idx, j]
            seen = ~np.isnan(o)
            ws = float(w[seen].sum())
            succ = float((w[seen] * o[seen]).sum())
            rate[t] = (1.0 + succ) / (2.0 + ws)
            support[t] = ws
        neigh = [
            Neighbour(self.ids[i], float(sims[i]), self.texts[i],
                      {t: float(v) for t, v in zip(self.templates, self._out[i], strict=True) if not np.isnan(v)})
            for i in idx[:n_explain]
        ]
        return KNNResult(rate, support, float(sims[idx[0]]) if len(idx) else 0.0, neigh)

    def state(self) -> dict[str, object]:
        return {"templates": self.templates, "k": self.k, "vecs": self._vecs, "out": self._out, "ids": self.ids,
                "texts": self.texts}

    @classmethod
    def from_state(cls, s: dict[str, object]) -> KNNMemory:
        m = cls(list(s["templates"]), int(s["k"]))  # type: ignore[call-overload, arg-type]
        m._vecs, m._out = s["vecs"], s["out"]  # type: ignore[assignment]
        m.ids, m.texts = list(s["ids"]), list(s["texts"])  # type: ignore[call-overload]
        return m
