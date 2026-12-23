"""Group fairness: accuracy disparity across a protected attribute.

Disparity is ``max_g acc_g - min_g acc_g`` over groups with at least ``min_group_size``
examples. Promotion is gated on the *change* in disparity relative to the champion, so a
specialization may not buy average accuracy by widening the gap between groups.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GroupReport:
    accuracy: dict[str, float]
    support: dict[str, int]
    excluded: tuple[str, ...]

    @property
    def disparity(self) -> float:
        vals = list(self.accuracy.values())
        return float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0

    @property
    def worst_group(self) -> str | None:
        return min(self.accuracy, key=lambda g: (self.accuracy[g], g)) if self.accuracy else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "support": self.support,
            "excluded": list(self.excluded),
            "disparity": self.disparity,
            "worst_group": self.worst_group,
        }


def group_report(
    records: Sequence[Mapping[str, Any]], correct: Sequence[float], field: str, *, min_group_size: int = 10
) -> GroupReport:
    """Per-group accuracy. Raises ``KeyError`` if any record lacks ``field`` (fail-closed)."""
    if len(records) != len(correct):
        raise ValueError("records and correct must have equal length")
    groups: dict[str, list[float]] = {}
    for r, c in zip(records, correct, strict=True):
        if field not in r:
            raise KeyError(f"record {r.get('id')!r} has no fairness field {field!r}")
        groups.setdefault(str(r[field]), []).append(float(c))
    acc, sup, excl = {}, {}, []
    for g in sorted(groups):
        if len(groups[g]) >= min_group_size:
            acc[g] = float(np.mean(groups[g]))
            sup[g] = len(groups[g])
        else:
            excl.append(g)
    return GroupReport(acc, sup, tuple(excl))
