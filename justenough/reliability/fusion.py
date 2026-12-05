"""Reliability engine: run signals -> calibrated P(correct).

Raw signals are individually weak and badly scaled: a small model's token
log-probabilities are over-confident, a verifier's "correct" is a coarse
binary, retrieval similarity says nothing about the generator. The engine
fuses them:

1. **Signal extraction** (``signal_vector``): a fixed, named feature vector
   from the run's node signals plus the need estimator's prior for the
   route. Missing signals (no verifier ran, the provider returns no
   log-probs) get a neutral value *and* a "present" indicator, so the model
   learns what a missing signal means instead of mistaking it for a bad one.
2. **Logistic fusion** over standardised features, with a route-family
   one-hot so one model serves every template.
3. **Isotonic calibration** fitted on out-of-fold fusion scores.

Fitted on the train split's oracle rows; evaluated on cal. The gate in
Phase 8 thresholds this probability.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from justenough.planner.templates import TEMPLATES

ARMS = ("cache/tool", "small", "rag+medium", "medium+think/sc", "strong", "strong+verify")

# (name, default when missing); each optional signal also gets a has_<name> indicator.
OPTIONAL = (
    ("logprob_mean", -0.5), ("logprob_min", -3.0), ("prob_mean", 0.8),
    ("verifier_score", 0.5), ("verifier_incorrect", 0.0),
    ("claim_support_ratio", 0.5), ("min_claim_support", 0.5),
    ("sc_agreement", 0.5),
    ("top1_score", 0.5), ("mean_topk_score", 0.5), ("untrusted_share", 0.0),
)
ALWAYS = ("prior_p", "hedge_score", "refusal", "empty", "truncated", "log_answer_len", "tool_used", "failed_over")


def feature_names() -> list[str]:
    return [*ALWAYS, *(n for n, _ in OPTIONAL), *(f"has_{n}" for n, _ in OPTIONAL), *(f"arm={a}" for a in ARMS)]


def _get(sig: dict[str, float], name: str) -> float | None:
    """Prefer the unprefixed (output node) signal, else any node's."""
    if name in sig:
        return float(sig[name])
    for k, v in sig.items():
        if k.endswith("." + name):
            return float(v)
    return None


def signal_vector(signals: dict[str, float], template: str, prior_p: float) -> np.ndarray:
    arm = TEMPLATES[template].arm if template in TEMPLATES else "small"
    tool_used = any(k.startswith("tool.") for k in signals)
    always = [
        prior_p,
        _get(signals, "hedge_score") or 0.0,
        _get(signals, "refusal") or 0.0,
        _get(signals, "empty") or 0.0,
        _get(signals, "truncated") or 0.0,
        math.log1p(_get(signals, "answer_len") or 0.0),
        float(tool_used),
        _get(signals, "failed_over") or 0.0,
    ]
    vals, has = [], []
    for name, default in OPTIONAL:
        v = _get(signals, name)
        vals.append(default if v is None or not math.isfinite(v) else v)
        has.append(0.0 if v is None else 1.0)
    onehot = [1.0 if arm == a else 0.0 for a in ARMS]
    return np.asarray(always + vals + has + onehot, dtype=np.float64)


@dataclass(slots=True)
class FusionModel:
    scaler: Any
    logit: Any
    iso: Any

    def raw(self, x: np.ndarray) -> np.ndarray:
        return self.logit.predict_proba(self.scaler.transform(np.atleast_2d(x)))[:, 1]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.iso.predict(self.raw(x)), 0.0, 1.0)

    def p_correct(self, signals: dict[str, float], template: str, prior_p: float) -> float:
        return float(self.predict(signal_vector(signals, template, prior_p))[0])

    def weights(self) -> list[tuple[str, float]]:
        w = self.logit.coef_[0]
        return sorted(zip(feature_names(), map(float, w), strict=True), key=lambda t: -abs(t[1]))

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, c: float = 0.5) -> FusionModel:
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        oof = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=2026).split(x, y):
            sc = StandardScaler().fit(x[tr])
            lr = LogisticRegression(C=c, max_iter=2000).fit(sc.transform(x[tr]), y[tr])
            oof[va] = lr.predict_proba(sc.transform(x[va]))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, y)
        scaler = StandardScaler().fit(x)
        logit = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(x), y)
        return cls(scaler, logit, iso)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, path: Path) -> FusionModel:
        obj = pickle.loads(path.read_bytes())  # trusted artefact produced by bench.train_reliability
        assert isinstance(obj, cls)
        return obj


# ----------------------------------------------------------------------------- metrics
def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability_curve(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return [{"bin": b / bins, "mean_p": float(p[idx == b].mean()), "frac_correct": float(y[idx == b].mean()),
             "n": int((idx == b).sum())} for b in range(bins) if (idx == b).any()]
