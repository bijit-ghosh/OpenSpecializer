"""Shadow evaluation: mirror live traffic to a candidate with zero user-facing impact.

The champion's answer is always the one returned. The candidate runs on the same request; any
candidate exception is *captured and counted* (it never reaches the user and never disappears).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from openspecializer.evaluation.stats import population_stability_index
from openspecializer.modeling import ModelClient, Prediction


@dataclass(frozen=True)
class ShadowReport:
    n: int
    agreement: float
    champion_error_rate: float
    candidate_error_rate: float
    champion_p95_ms: float
    candidate_p95_ms: float
    champion_accuracy: float | None
    candidate_accuracy: float | None
    confidence_psi: float
    edge_case_disagreements: tuple[str, ...]
    user_responses_from_champion: bool

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def run_shadow(
    champion: ModelClient,
    candidate: ModelClient,
    traffic: Sequence[dict[str, Any]],
    *,
    input_field: str = "input",
    label_field: str | None = "label",
    low_confidence: float = 0.5,
) -> tuple[ShadowReport, list[Prediction]]:
    served: list[Prediction] = []
    agree = c_err = k_err = 0
    c_lat: list[float] = []
    k_lat: list[float] = []
    c_conf: list[float] = []
    k_conf: list[float] = []
    c_ok: list[float] = []
    k_ok: list[float] = []
    edge: list[str] = []
    for r in traffic:
        text = r[input_field]
        champ = champion.predict(text)
        served.append(champ)  # user-facing path
        try:
            cand = candidate.predict(text)
        except Exception as exc:  # shadow isolation: record, never propagate to user
            cand = Prediction("", 0.0, (), "", 0.0, 0, 0.0, error=f"{type(exc).__name__}: {exc}")
        c_err += champ.error is not None
        k_err += cand.error is not None
        c_lat.append(champ.latency_ms)
        k_lat.append(cand.latency_ms)
        c_conf.append(champ.confidence)
        k_conf.append(cand.confidence)
        same = champ.label == cand.label and cand.error is None
        agree += same
        if not same and min(champ.confidence, cand.confidence) < low_confidence:
            edge.append(str(r.get("id")))
        if label_field and label_field in r:
            c_ok.append(float(champ.label == r[label_field]))
            k_ok.append(float(cand.label == r[label_field] and cand.error is None))
    n = len(traffic)
    if n == 0:
        raise ValueError("shadow evaluation requires traffic")
    report = ShadowReport(
        n=n,
        agreement=agree / n,
        champion_error_rate=c_err / n,
        candidate_error_rate=k_err / n,
        champion_p95_ms=float(np.percentile(c_lat, 95)),
        candidate_p95_ms=float(np.percentile(k_lat, 95)),
        champion_accuracy=float(np.mean(c_ok)) if c_ok else None,
        candidate_accuracy=float(np.mean(k_ok)) if k_ok else None,
        confidence_psi=population_stability_index(c_conf, k_conf, bins=5),
        edge_case_disagreements=tuple(sorted(edge)),
        user_responses_from_champion=True,
    )
    return report, served
