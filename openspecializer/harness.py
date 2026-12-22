"""Pluggable evaluation harnesses: bring any harness, keep the same governance.

The engine, the APO search and the Auditor all evaluate through an :class:`EvalHarness`, so
a team can plug in its own harness (lm-evaluation-harness tasks, OpenAI-style evals, a domain
rubric, an LLM judge calibrated by :mod:`openspecializer.evaluation.autorater`, …) and still
get paired significance testing, slice and safety non-regression, and signed verdicts.

The harness identity (``name``/``version``) is written into every eval report and the
Auditor refuses to promote when the report was produced by a different harness than the one
it re-runs (no silent metric swaps).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from openspecializer.core.schemas import TaskSpec
from openspecializer.evaluation.runner import EvalResult, Scorer, evaluate
from openspecializer.modeling import ModelClient, Prediction


class EvalHarness(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    def run(self, model: ModelClient, records: Sequence[dict[str, Any]], task: TaskSpec) -> EvalResult: ...


def harness_identity(h: EvalHarness) -> dict[str, str]:
    return {"name": h.name, "version": h.version}


@dataclass(frozen=True)
class ScoredHarness:
    """Generic harness: runs the model per record and scores each prediction with ``scorer``.

    Wrap any external metric (exact match, regex, BLEU/ROUGE, unit-test pass, rubric judge) as a
    scorer returning a value in [0, 1].
    """

    name: str = "exact_label_match"
    version: str = "1"
    scorer: Scorer | None = None
    workers: int = 1
    """Concurrent model calls (order-preserving; not part of the harness identity)."""

    def run(self, model: ModelClient, records: Sequence[dict[str, Any]], task: TaskSpec) -> EvalResult:
        return evaluate(
            model,
            records,
            input_field=task.input_field,
            label_field=task.label_field,
            slice_field=task.slice_field,
            scorer=self.scorer,
            workers=self.workers,
        )


DEFAULT_HARNESS = ScoredHarness()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def normalized_match(pred: Prediction, record: dict[str, Any]) -> float:
    """Case/whitespace-insensitive match of the generated text against the reference label."""
    return 1.0 if _norm(pred.output_text) == _norm(str(record.get("label", ""))) else 0.0


def contains_reference(pred: Prediction, record: dict[str, Any]) -> float:
    """1.0 when the reference answer appears in the generated text (open-ended QA style)."""
    ref = _norm(str(record.get("label", "")))
    return 1.0 if ref and ref in _norm(pred.output_text) else 0.0
