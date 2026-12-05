"""Need estimator: request -> need vector + calibrated P(success) per template.

Pipeline (no LLM call, typically a few ms after the shared embedding)::

    text ─┬─ hand features (features.py)                ─┐
          ├─ MiniLM vector ── PCA(16) ───────────────────┤
          │               └── kNN outcome memory ────────┼─> LightGBM head per template
          └─ privacy classifier (privacy.py)            │      └─> isotonic calibration
                                                         └─> need vector

Training uses only the **train** split of the oracle table. Each template
head is a small LightGBM model on hand features, embedding PCA components
and that template's kNN success rate (computed leave-one-out on train, so
the head never sees a row's own label through the memory). Probabilities
are calibrated with isotonic regression on 5-fold out-of-fold predictions.
A template with too few labels, or only one class, falls back to the kNN
rate alone, which is already a smoothed probability.

Explanations: LightGBM's exact per-feature contributions (TreeSHAP via
``pred_contrib``) for the chosen template, plus the nearest past requests
and how each template fared on them.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from justenough.core.logging import get_logger
from justenough.core.types import Modality, NeedVector, PrivacyLevel, RiskClass
from justenough.estimator.features import (
    FEATURE_NAMES,
    RequestView,
    featurize,
    risk_score,
    tool_type,
)
from justenough.estimator.knn import KNNMemory, Neighbour
from justenough.estimator.privacy import PrivacyFinding, classify

log = get_logger(__name__)

N_PCA = 16
MIN_ROWS, MIN_MINORITY = 40, 5
LGB_PARAMS: dict[str, Any] = {
    "objective": "binary", "learning_rate": 0.05, "num_leaves": 8, "min_data_in_leaf": 12,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbose": -1, "seed": 2026, "num_threads": 1,
}
N_ROUNDS = 150


def feature_names() -> list[str]:
    return [*FEATURE_NAMES, *(f"emb_pc{i}" for i in range(N_PCA)), "knn_rate", "knn_support", "knn_max_sim"]


@dataclass(slots=True)
class Estimate:
    need: NeedVector
    p_success: dict[str, float]
    privacy: PrivacyFinding
    neighbours: list[Neighbour] = field(default_factory=list)
    contributions: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "need": self.need.as_dict(),
            "p_success": {k: round(v, 4) for k, v in self.p_success.items()},
            "privacy": {"level": self.privacy.level.value, "kinds": self.privacy.kinds},
            "neighbours": [{"id": n.item_id, "sim": round(n.sim, 3), "text": n.text[:120], "outcomes": n.outcomes}
                           for n in self.neighbours],
            "why": {t: [(f, round(c, 4)) for f, c in cs] for t, cs in self.contributions.items()},
            "ms": round(self.ms, 2),
        }


class _Head:
    """One template's model: LightGBM + isotonic, or the kNN rate alone."""

    def __init__(self, booster: Any = None, iso: Any = None) -> None:
        self.booster, self.iso = booster, iso

    @property
    def learned(self) -> bool:
        return self.booster is not None

    def predict(self, x: np.ndarray, knn_rate: float) -> float:
        if self.booster is None:
            return knn_rate
        raw = float(self.booster.predict(x[None, :])[0])
        return float(self.iso.predict([raw])[0]) if self.iso is not None else raw

    def contrib(self, x: np.ndarray, names: list[str], top: int = 5) -> list[tuple[str, float]]:
        if self.booster is None:
            return [("knn_rate", 0.0)]
        c = self.booster.predict(x[None, :], pred_contrib=True)[0][:-1]
        order = np.argsort(-np.abs(c))[:top]
        return [(names[i], float(c[i])) for i in order]


class NeedEstimator:
    def __init__(self, templates: list[str], memory: KNNMemory, pca: Any, heads: dict[str, _Head]) -> None:
        self.templates, self.memory, self.pca, self.heads = templates, memory, pca, heads
        self.names = feature_names()

    # ------------------------------------------------------------------ inference
    def _x(self, hand: np.ndarray, pcs: np.ndarray, rate: float, support: float, max_sim: float) -> np.ndarray:
        return np.concatenate([hand, pcs, np.array([rate, support, max_sim], dtype=np.float32)])

    def estimate(self, view: RequestView, vec: np.ndarray, *, exclude: str | None = None,
                 explain: bool = True) -> Estimate:
        t0 = time.perf_counter()
        hand = featurize(view)
        pcs = self.pca.transform(vec[None, :])[0].astype(np.float32)
        kn = self.memory.query(vec, exclude=exclude)
        p: dict[str, float] = {}
        xs: dict[str, np.ndarray] = {}
        for t in self.templates:
            xs[t] = self._x(hand, pcs, kn.rate[t], kn.support[t], kn.max_sim)
            p[t] = float(np.clip(self.heads[t].predict(xs[t], kn.rate[t]), 0.0, 1.0))
        need = self._need(view, p, kn.max_sim)
        contrib: dict[str, list[tuple[str, float]]] = {}
        if explain and p:
            best = max(p, key=lambda t: p[t])
            contrib[best] = self.heads[best].contrib(xs[best], self.names)
        privacy = classify(view.text)
        need.privacy = privacy.level
        return Estimate(need, p, privacy, kn.neighbours if explain else [], contrib, (time.perf_counter() - t0) * 1000)

    def _need(self, view: RequestView, p: dict[str, float], max_sim: float) -> NeedVector:
        hand = dict(zip(FEATURE_NAMES, featurize(view), strict=True))
        tool, ttype = tool_type(view)
        p_small = p.get("T2", 0.5)
        p_mid = p.get("T3", 0.5)
        reasoning = float(np.clip(0.7 * (1.0 - p_small) + 0.1 * min(hand["reasoning_words"], 3.0), 0.0, 1.0))
        info = 0.0
        if view.kb:
            gain = p.get("T4", p_mid) - p_mid
            info = float(np.clip(0.5 + 1.5 * gain, 0.0, 1.0))
        risk = risk_score(view)
        risk_cls = RiskClass.HIGH if risk >= 0.7 else RiskClass.MEDIUM if risk >= 0.35 else RiskClass.LOW
        best = max(p.values()) if p else 0.5
        uncertainty = float(np.clip(0.6 * (1.0 - abs(2.0 * best - 1.0)) + 0.4 * (1.0 - max_sim), 0.0, 1.0))
        return NeedVector(
            reasoning=reasoning, info_dependency=info, tool=tool, tool_type=ttype,
            modality=Modality.IMAGE if view.has_image else Modality.TEXT, risk=risk, risk_class=risk_cls,
            uncertainty=uncertainty, privacy=PrivacyLevel.PUBLIC,
        )

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        heads = {t: (h.booster.model_to_string() if h.booster is not None else None, h.iso) for t, h in self.heads.items()}
        with path.open("wb") as f:
            pickle.dump({"templates": self.templates, "memory": self.memory.state(), "pca": self.pca, "heads": heads}, f)

    @classmethod
    def load(cls, path: Path) -> NeedEstimator:
        import lightgbm as lgb

        with path.open("rb") as f:
            s = pickle.load(f)
        heads = {t: _Head(lgb.Booster(model_str=b) if b else None, iso) for t, (b, iso) in s["heads"].items()}
        return cls(s["templates"], KNNMemory.from_state(s["memory"]), s["pca"], heads)

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(cls, ids: list[str], views: list[RequestView], vecs: np.ndarray,
            labels: dict[str, dict[str, float]], templates: list[str], k: int = 12) -> NeedEstimator:
        """``labels[item_id][template]`` is 1.0 / 0.0 for observed outcomes (train split only)."""
        import lightgbm as lgb
        from sklearn.decomposition import PCA
        from sklearn.isotonic import IsotonicRegression
        from sklearn.model_selection import StratifiedKFold

        memory = KNNMemory(templates, k=k)
        memory.add_many(ids, [v.text for v in views], vecs, [labels.get(i, {}) for i in ids])
        pca = PCA(n_components=N_PCA, random_state=2026).fit(vecs)
        pcs = pca.transform(vecs).astype(np.float32)
        hands = np.stack([featurize(v) for v in views])
        loo = [memory.query(vecs[i], exclude=ids[i], n_explain=0) for i in range(len(ids))]

        heads: dict[str, _Head] = {}
        for t in templates:
            rows = [i for i, iid in enumerate(ids) if t in labels.get(iid, {})]
            y = np.array([labels[ids[i]][t] for i in rows], dtype=np.float32)
            minority = int(min(y.sum(), len(y) - y.sum())) if len(y) else 0
            if len(rows) < MIN_ROWS or minority < MIN_MINORITY:
                log.info("estimator_head_fallback", template=t, rows=len(rows), minority=minority)
                heads[t] = _Head()
                continue
            x = np.stack([np.concatenate([hands[i], pcs[i], np.array([loo[i].rate[t], loo[i].support[t], loo[i].max_sim],
                                                                       dtype=np.float32)]) for i in rows])
            oof = np.zeros(len(rows))
            folds = StratifiedKFold(n_splits=min(5, minority), shuffle=True, random_state=2026)
            for tr, va in folds.split(x, y):
                b = lgb.train(LGB_PARAMS, lgb.Dataset(x[tr], y[tr]), N_ROUNDS)
                oof[va] = b.predict(x[va])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(oof, y)
            booster = lgb.train(LGB_PARAMS, lgb.Dataset(x, y, feature_name=feature_names()), N_ROUNDS)
            heads[t] = _Head(booster, iso)
        return cls(templates, memory, pca, heads)
