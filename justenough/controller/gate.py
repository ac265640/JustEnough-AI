"""End-to-end reliability gate calibrated with Learn-then-Test (LTT).

The gate accepts an answer when the reliability engine's P(correct) >= tau.
tau is chosen so that, with probability at least 1 - delta over the draw of
the calibration set, the error rate **among accepted answers of the whole
adaptive pipeline** is at most alpha (Angelopoulos et al., "Learn then Test",
2021). The calibration data are the *final* outcomes of replaying the full
controller (planner, gate, repairs) on the cal split, so the guarantee covers
the adaptive mixture, not one model in isolation.

Procedure
* Candidate thresholds tau_1 > tau_2 > ... (strictest first).
* For each, n accepted and k wrong; the exact binomial p-value for
  H0: risk(tau) > alpha is P(Binomial(n, alpha) <= k).
* Fixed-sequence testing: walk from the strictest tau and keep rejecting
  H0 at level delta; stop at the first failure. The loosest tau whose H0 was
  rejected is returned. No multiplicity correction is needed for a fixed
  sequence. Thresholds so strict that fewer than n_min answers pass, where
  n_min is the smallest count at which even zero errors could reject H0
  ((1 - alpha)^n_min <= delta; 22 for alpha = 0.1), carry no evidence and
  are skipped rather than tested. The skip floor is never below N_FLOOR (30):
  on a handful of answers a single unlucky error ends the sequence early, so
  a looser alpha could certify less than a stricter one. The skip depends
  only on how many answers pass, never on their labels, so the fixed
  sequence stays valid. Thresholds that would release under a quarter of
  the calibration answers are skipped by the same count-only rule. If nothing is rejected, the gate accepts nothing (tau = 1.0
  plus abstain / escalate), which is the honest answer when calibration data
  are too few to certify alpha.

The guarantee holds under exchangeability of calibration and test requests;
we claim only what the validity plot on held-out data shows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom


@dataclass(slots=True)
class GateFit:
    alpha: float
    delta: float
    tau: float
    n_accepted: int
    n_errors: int
    p_value: float
    certified: bool
    path: list[dict[str, float]] = field(default_factory=list)

    def accept(self, p_correct: float) -> bool:
        return self.certified and p_correct >= self.tau


def binomial_p_value(k: int, n: int, alpha: float) -> float:
    """P(Binomial(n, alpha) <= k): small when k errors in n is implausibly few under risk > alpha."""
    if n == 0:
        return 1.0
    return float(binom.cdf(k, n, alpha))


# A coarse grid keeps the fixed sequence from stalling on the first, data-poor
# thresholds (a 0.005-step grid would test tau = 0.995 on a handful of items).
DEFAULT_GRID = np.round(np.arange(0.975, 0.0, -0.025), 3)


def min_accepted(alpha: float, delta: float) -> int:
    """Smallest n at which even zero errors can reject H0: (1 - alpha)^n <= delta."""
    return int(np.ceil(np.log(delta) / np.log(1.0 - alpha)))


N_FLOOR = 30


MIN_COVERAGE = 0.25


def ltt_select(stats: Sequence[tuple[float, int, int]], alpha: float, delta: float = 0.1,
               n_total: int | None = None) -> GateFit:
    """Fixed-sequence LTT over ``(tau, n_accepted, n_errors)`` ordered strictest first.

    With ``n_total`` (calibration size), thresholds accepting fewer than
    MIN_COVERAGE of it are skipped too: a gate that releases under a quarter
    of answers is of no practical use, and testing it first lets a few
    unlucky errors end the sequence. Like the floor, the rule uses counts only.
    """
    n_min = max(min_accepted(alpha, delta), N_FLOOR, int(np.ceil(MIN_COVERAGE * n_total)) if n_total else 0)
    best: GateFit | None = None
    path = []
    for tau, n, k in stats:
        pv = binomial_p_value(k, n, alpha)
        path.append({"tau": float(tau), "n_accepted": n, "errors": k, "p_value": pv})
        if n < n_min:
            continue  # too few accepted answers to carry evidence either way
        if pv > delta:
            break
        best = GateFit(alpha, delta, float(tau), n, k, pv, True)
    if best is None:
        return GateFit(alpha, delta, 1.0, 0, 0, 1.0, False, path)
    best.path = path
    return best


def fit_gate(p_correct: Sequence[float], correct: Sequence[bool], alpha: float, delta: float = 0.1,
             grid: Sequence[float] | None = None) -> GateFit:
    p = np.asarray(p_correct, dtype=float)
    y = np.asarray(correct, dtype=bool)
    taus = sorted(set(np.round(grid if grid is not None else DEFAULT_GRID, 4)), reverse=True)
    stats = []
    for tau in taus:
        acc = p >= tau
        stats.append((float(tau), int(acc.sum()), int((acc & ~y).sum())))
    return ltt_select(stats, alpha, delta)
