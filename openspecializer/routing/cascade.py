"""Cascade routing: answer with a cheap model when it is confident, escalate otherwise.

``optimize_cascade`` picks the escalation threshold that minimises expected cost subject to
an explicit accuracy budget relative to always using the strong model. Escalated requests pay
for *both* calls (the cheap model has already run). Fit it on held-out data (e.g. the
validation split); numbers computed on the data used to choose the threshold are optimistic.
The chosen threshold maps onto ``RoutingPolicy.confidence_threshold``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CascadePoint:
    threshold: float | None
    """Accept the cheap answer when its confidence >= threshold (None = always escalate)."""
    accuracy: float
    mean_cost_usd: float
    escalation_rate: float


@dataclass(frozen=True)
class CascadePlan:
    chosen: CascadePoint | None
    strong_only: CascadePoint
    cheap_only: CascadePoint
    frontier: tuple[CascadePoint, ...]
    max_accuracy_loss: float

    @property
    def savings(self) -> float:
        """Fractional cost saving of the chosen cascade vs. always using the strong model."""
        if self.chosen is None or self.strong_only.mean_cost_usd <= 0:
            return 0.0
        return 1.0 - self.chosen.mean_cost_usd / self.strong_only.mean_cost_usd

    def to_dict(self) -> dict[str, object]:
        return {
            "chosen": None if self.chosen is None else self.chosen.__dict__,
            "strong_only": self.strong_only.__dict__,
            "cheap_only": self.cheap_only.__dict__,
            "savings": self.savings,
            "max_accuracy_loss": self.max_accuracy_loss,
            "frontier": [p.__dict__ for p in self.frontier],
        }


def _arr(x: Sequence[float] | float, n: int) -> np.ndarray:
    a = np.full(n, float(x)) if isinstance(x, int | float) else np.asarray(x, dtype=float)
    if a.shape != (n,):
        raise ValueError("per-example arrays must all have the same length")
    return a


def optimize_cascade(
    cheap_confidence: Sequence[float],
    cheap_correct: Sequence[float],
    strong_correct: Sequence[float],
    *,
    cheap_cost: Sequence[float] | float,
    strong_cost: Sequence[float] | float,
    max_accuracy_loss: float = 0.01,
) -> CascadePlan:
    n = len(cheap_confidence)
    if n == 0:
        raise ValueError("need at least one example")
    if not 0 <= max_accuracy_loss <= 1:
        raise ValueError("max_accuracy_loss must lie in [0, 1]")
    conf = _arr(cheap_confidence, n)
    cc, sc = _arr(cheap_correct, n), _arr(strong_correct, n)
    ccost, scost = _arr(cheap_cost, n), _arr(strong_cost, n)

    def point(t: float) -> CascadePoint:
        esc = conf < t
        acc = float(np.where(esc, sc, cc).mean())
        cost = float((ccost + np.where(esc, scost, 0.0)).mean())
        return CascadePoint(float(t), acc, cost, float(esc.mean()))

    strong_only = CascadePoint(None, float(sc.mean()), float(scost.mean()), 1.0)
    cheap_only = point(0.0)
    # Every distinct confidence is a candidate threshold (plus "never accept": escalate all).
    pts = [point(t) for t in sorted({0.0, *conf.tolist(), float(np.nextafter(conf.max(), 2.0))})]
    floor = strong_only.accuracy - max_accuracy_loss - 1e-12
    feasible = [p for p in pts if p.accuracy >= floor]
    chosen = min(feasible, key=lambda p: (p.mean_cost_usd, -p.accuracy, p.threshold or 0.0), default=None)
    if chosen is not None and chosen.mean_cost_usd >= strong_only.mean_cost_usd:
        chosen = None  # cascading does not pay off: use the strong model directly
    # Pareto frontier (cost ascending, strictly increasing accuracy).
    frontier: list[CascadePoint] = []
    for p in sorted(pts, key=lambda p: (p.mean_cost_usd, -p.accuracy)):
        if not frontier or p.accuracy > frontier[-1].accuracy:
            frontier.append(p)
    return CascadePlan(chosen, strong_only, cheap_only, tuple(frontier), max_accuracy_loss)
