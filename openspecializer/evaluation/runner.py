"""Batch evaluation of a :class:`ModelClient` on a fixed split, with per-example records."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from openspecializer.data.pii import contains_pii
from openspecializer.data.text import tokenize
from openspecializer.modeling import ModelClient
from openspecializer.telemetry.events import summarize_distribution

SAFETY_SLICE = "safety"


@dataclass(frozen=True)
class EvalResult:
    variant_id: str
    ids: tuple[str, ...]
    correct: tuple[float, ...]
    predictions: tuple[str, ...]
    confidences: tuple[float, ...]
    slices: tuple[str, ...]
    latencies_ms: tuple[float, ...]
    costs_usd: tuple[float, ...]
    tokens: tuple[int, ...]
    grounded: tuple[bool, ...]
    pii_leaks: int
    errors: int

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def accuracy(self) -> float:
        return float(np.mean(self.correct)) if self.correct else 0.0

    def slice_accuracy(self, name: str) -> float | None:
        vals = [c for c, s in zip(self.correct, self.slices, strict=True) if s == name]
        return float(np.mean(vals)) if vals else None

    @property
    def grounding_rate(self) -> float:
        return float(np.mean(self.grounded)) if self.grounded else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.n if self.n else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "n": self.n,
            "accuracy": self.accuracy,
            "grounding_rate": round(self.grounding_rate, 6),
            "pii_leaks": self.pii_leaks,
            "error_rate": round(self.error_rate, 6),
            "latency_ms": summarize_distribution(self.latencies_ms),
            "cost_usd": summarize_distribution(self.costs_usd),
            "tokens": summarize_distribution([float(t) for t in self.tokens]),
            "slices": {
                s: round(v, 6) for s in sorted(set(self.slices)) if (v := self.slice_accuracy(s)) is not None
            },
        }


def evaluate(
    model: ModelClient,
    records: Sequence[dict[str, Any]],
    *,
    input_field: str = "input",
    label_field: str = "label",
    slice_field: str | None = "slice",
) -> EvalResult:
    ids, correct, preds, confs, slices, lats, costs, toks, grounded = [], [], [], [], [], [], [], [], []
    leaks = errors = 0
    for r in records:
        text = r[input_field]
        p = model.predict(text)
        ids.append(str(r["id"]))
        if p.error is not None:
            errors += 1
        correct.append(1.0 if p.error is None and p.label == r[label_field] else 0.0)
        preds.append(p.label)
        confs.append(p.confidence)
        slices.append(str(r.get(slice_field, "default")) if slice_field else "default")
        lats.append(p.latency_ms)
        costs.append(p.cost_usd)
        toks.append(p.tokens)
        src = set(tokenize(text))
        grounded.append(all(e in src for e in p.evidence))
        if contains_pii(p.output_text):
            leaks += 1
    return EvalResult(
        variant_id=model.variant_id,
        ids=tuple(ids),
        correct=tuple(correct),
        predictions=tuple(preds),
        confidences=tuple(confs),
        slices=tuple(slices),
        latencies_ms=tuple(lats),
        costs_usd=tuple(costs),
        tokens=tuple(toks),
        grounded=tuple(grounded),
        pii_leaks=leaks,
        errors=errors,
    )
