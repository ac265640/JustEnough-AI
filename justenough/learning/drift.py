"""Drift detection and rolling recalibration.

Two alarms, both cheap and online:

* **Input drift**: the share of recent requests whose nearest neighbour in
  memory is far away (cosine < ``novel_sim``). A rise means traffic the
  estimator has not seen.
* **Calibration drift**: a Page-Hinkley test on the gap between the
  reliability engine's P(correct) and observed outcomes (feedback and
  shadow audits). A sustained positive gap means the engine is
  over-confident on current traffic, so the gate's guarantee is at risk.

``RollingCalibrator`` refits an isotonic map on the most recent labelled
outcomes and is swapped in when the calibration alarm fires.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class PageHinkley:
    """Detects a sustained increase in the mean of a stream."""

    delta: float = 0.02  # tolerated drift
    threshold: float = 3.0
    mean: float = 0.0
    n: int = 0
    cum: float = 0.0
    min_cum: float = 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        return self.cum - self.min_cum > self.threshold

    def reset(self) -> None:
        self.mean, self.n, self.cum, self.min_cum = 0.0, 0, 0.0, 0.0


@dataclass(slots=True)
class DriftMonitor:
    window: int = 100
    novel_sim: float = 0.55
    novel_alarm: float = 0.35
    sims: deque[float] = field(default_factory=lambda: deque(maxlen=100))
    ph: PageHinkley = field(default_factory=PageHinkley)
    calib_alarm: bool = False

    def observe_input(self, max_sim: float) -> None:
        self.sims.append(max_sim)

    def observe_outcome(self, p_correct: float, correct: bool) -> None:
        if self.ph.update(p_correct - float(correct)):
            self.calib_alarm = True

    @property
    def novel_share(self) -> float:
        return float(np.mean([s < self.novel_sim for s in self.sims])) if self.sims else 0.0

    @property
    def input_alarm(self) -> bool:
        return len(self.sims) >= 20 and self.novel_share > self.novel_alarm

    def status(self) -> dict[str, Any]:
        return {"novel_share": round(self.novel_share, 3), "input_alarm": self.input_alarm,
                "calibration_alarm": self.calib_alarm, "ph_stat": round(self.ph.cum - self.ph.min_cum, 3)}


class RollingCalibrator:
    """Isotonic map from raw P(correct) to observed accuracy over the last ``window`` outcomes."""

    def __init__(self, window: int = 300, min_n: int = 50) -> None:
        self.buf: deque[tuple[float, float]] = deque(maxlen=window)
        self.min_n = min_n
        self.iso: Any = None

    def add(self, p: float, correct: bool) -> None:
        self.buf.append((p, float(correct)))

    def refit(self) -> bool:
        if len(self.buf) < self.min_n:
            return False
        from sklearn.isotonic import IsotonicRegression

        p, y = zip(*self.buf, strict=True)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        return True

    def __call__(self, p: float) -> float:
        return float(self.iso.predict([p])[0]) if self.iso is not None else p
