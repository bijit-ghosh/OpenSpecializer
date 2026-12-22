"""Confidence calibration: expected (over-)calibration error, Brier score, reliability bins.

A specialized model that becomes more accurate but wildly over-confident breaks every
downstream consumer of its confidence (the router's escalation threshold, human review
queues, abstention). The Auditor therefore gates on the *change* in over-confidence error (OCE: the part
of ECE where confidence exceeds accuracy) between champion and candidate, recomputed from the
raw per-example confidences. Under-confidence fails safe (more escalations, never silent
errors), so it is reported but not gated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    ece: float
    oce: float
    mce: float
    brier: float
    mean_confidence: float
    accuracy: float
    bins: tuple[ReliabilityBin, ...]

    @property
    def overconfidence(self) -> float:
        """Mean confidence minus accuracy (> 0 = over-confident)."""
        return self.mean_confidence - self.accuracy

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "ece": self.ece,
            "oce": self.oce,
            "mce": self.mce,
            "brier": self.brier,
            "mean_confidence": self.mean_confidence,
            "accuracy": self.accuracy,
            "overconfidence": self.overconfidence,
            "bins": [b.__dict__ for b in self.bins],
        }


def calibration_report(
    confidences: Sequence[float], correct: Sequence[float], *, bins: int = 10
) -> CalibrationReport:
    """Equal-width reliability analysis. ``correct`` scores are binarized at 0.5."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have equal length")
    if bins < 1:
        raise ValueError("bins must be >= 1")
    c = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    y = (np.asarray(correct, dtype=float) >= 0.5).astype(float)
    n = len(c)
    if n == 0:
        return CalibrationReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ())
    edges = np.linspace(0.0, 1.0, bins + 1)
    # Right-closed bins, with confidence 0 falling in the first bin.
    idx = np.clip(np.searchsorted(edges, c, side="left") - 1, 0, bins - 1)
    out: list[ReliabilityBin] = []
    ece = oce = mce = 0.0
    for b in range(bins):
        mask = idx == b
        k = int(mask.sum())
        if k == 0:
            continue
        conf_b = float(c[mask].mean())
        acc_b = float(y[mask].mean())
        gap = abs(conf_b - acc_b)
        ece += k / n * gap
        oce += k / n * max(0.0, conf_b - acc_b)
        mce = max(mce, gap)
        out.append(ReliabilityBin(float(edges[b]), float(edges[b + 1]), k, conf_b, acc_b))
    return CalibrationReport(
        n=n,
        ece=float(ece),
        oce=float(oce),
        mce=float(mce),
        brier=float(np.mean((c - y) ** 2)),
        mean_confidence=float(c.mean()),
        accuracy=float(y.mean()),
        bins=tuple(out),
    )
