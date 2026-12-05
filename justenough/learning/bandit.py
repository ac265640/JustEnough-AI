"""Contextual Thompson bandit: 8 request clusters x 6 macro-arms.

48 cells converge in a few hundred requests, where a per-template x
per-feature bandit would not. Each cell keeps a Beta posterior over the
arm's *success* on that cluster, warm-started from oracle labels (pseudo-
counts capped so live feedback can still move it). The planner uses the
posterior to correct the need estimator's predictions online:

    p_adjusted = (1 - w) * p_estimator + w * posterior_mean,
    w = n_live / (n_live + n0)

so a cell with no live evidence leaves the estimator untouched and a cell
with a lot of live evidence dominates. ``sample`` draws from the posterior
for exploration (used by the drift experiment and the bandit view).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from justenough.planner.templates import MACRO_ARMS, TEMPLATES

N_CLUSTERS = 8
WARM_CAP = 20.0  # max pseudo-observations per cell from offline labels


@dataclass(slots=True)
class Cell:
    alpha: float = 1.0
    beta: float = 1.0
    n_live: int = 0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


@dataclass(slots=True)
class ArmBandit:
    centroids: np.ndarray
    cells: dict[tuple[int, str], Cell] = field(default_factory=dict)
    n0: float = 10.0
    rng: Any = field(default_factory=lambda: np.random.default_rng(2026))

    def cluster(self, vec: np.ndarray) -> int:
        return int(np.argmax(self.centroids @ vec))

    def cell(self, c: int, arm: str) -> Cell:
        return self.cells.setdefault((c, arm), Cell())

    def update(self, vec: np.ndarray, template: str, success: bool, live: bool = True) -> None:
        cell = self.cell(self.cluster(vec), TEMPLATES[template].arm)
        cell.alpha += float(success)
        cell.beta += 1.0 - float(success)
        cell.n_live += int(live)

    def adjust(self, vec: np.ndarray, p: dict[str, float]) -> dict[str, float]:
        c = self.cluster(vec)
        out = {}
        for t, v in p.items():
            cell = self.cells.get((c, TEMPLATES[t].arm)) if t in TEMPLATES else None
            if cell is None or cell.n_live == 0:
                out[t] = v
                continue
            w = cell.n_live / (cell.n_live + self.n0)
            out[t] = (1 - w) * v + w * cell.mean
        return out

    def sample(self, vec: np.ndarray) -> dict[str, float]:
        c = self.cluster(vec)
        return {a: float(self.rng.beta(self.cell(c, a).alpha, self.cell(c, a).beta)) for a in MACRO_ARMS}

    def table(self) -> list[dict[str, Any]]:
        return [{"cluster": c, "arm": a, "mean": round(cell.mean, 3), "alpha": round(cell.alpha, 2), "beta": round(cell.beta, 2),
                 "n_live": cell.n_live} for (c, a), cell in sorted(self.cells.items())]

    @classmethod
    def warm_start(cls, vecs: np.ndarray, outcomes: list[dict[str, float]], k: int = N_CLUSTERS) -> ArmBandit:
        """KMeans clusters over training embeddings; Beta pseudo-counts from oracle outcomes (capped)."""
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=k, n_init=10, random_state=2026).fit(vecs)
        cents = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
        b = cls(cents.astype(np.float32))
        counts: dict[tuple[int, str], list[float]] = {}
        for lab, o in zip(km.labels_, outcomes, strict=True):
            for t, s in o.items():
                if t in TEMPLATES:
                    counts.setdefault((int(lab), TEMPLATES[t].arm), []).append(s)
        for key, ss in counts.items():
            n = len(ss)
            scale = min(1.0, WARM_CAP / n)
            b.cells[key] = Cell(1.0 + scale * sum(ss), 1.0 + scale * (n - sum(ss)), 0)
        return b
