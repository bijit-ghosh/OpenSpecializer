"""LLM-as-a-judge calibration against human anchor sets.

Tracks agreement, (weighted) Cohen's kappa, position bias, verbosity bias and score drift so
autoraters can be trusted (or blocked) as eval volume scales.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from openspecializer.evaluation.stats import population_stability_index


def cohens_kappa(a: Sequence[int], b: Sequence[int], *, weights: str | None = None) -> float:
    """Cohen's kappa for ordinal/categorical labels; ``weights`` in {None, 'linear', 'quadratic'}."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("kappa requires equal-length, non-empty label sequences")
    cats = sorted(set(a) | set(b))
    k = len(cats)
    if k == 1:
        return 1.0
    index = {c: i for i, c in enumerate(cats)}
    obs = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        obs[index[x], index[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    i, j = np.indices((k, k))
    if weights is None:
        w = (i != j).astype(float)
    elif weights == "linear":
        w = np.abs(i - j) / (k - 1)
    elif weights == "quadratic":
        w = ((i - j) / (k - 1)) ** 2
    else:
        raise ValueError(f"unknown weights {weights!r}")
    denom = float((w * exp).sum())
    if denom == 0:
        return 1.0
    return float(1.0 - (w * obs).sum() / denom)


@dataclass(frozen=True)
class AnchorItem:
    item_id: str
    prompt: str
    response_a: str
    response_b: str
    human_score_a: int
    human_preference: int  # 0 -> A preferred, 1 -> B preferred


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    agreement: float
    kappa: float
    preference_agreement: float
    position_bias: float  # P(judge prefers first slot) - 0.5 after swap-averaging
    verbosity_bias: float  # Spearman corr(score residual, length)
    drift_psi: float | None
    passed: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


ScoreFn = Callable[[str, str], int]  # (prompt, response) -> ordinal score
PreferFn = Callable[[str, str, str], int]  # (prompt, first, second) -> 0 first / 1 second


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def calibrate(
    anchors: Sequence[AnchorItem],
    score_fn: ScoreFn,
    prefer_fn: PreferFn,
    *,
    min_kappa: float = 0.6,
    max_position_bias: float = 0.1,
    max_verbosity_bias: float = 0.3,
    previous_scores: Sequence[float] | None = None,
    max_drift_psi: float = 0.2,
) -> CalibrationReport:
    if not anchors:
        raise ValueError("calibration requires a non-empty human anchor set")
    human = [a.human_score_a for a in anchors]
    judge = [score_fn(a.prompt, a.response_a) for a in anchors]
    agreement = float(np.mean([h == j for h, j in zip(human, judge, strict=True)]))
    kappa = cohens_kappa(human, judge, weights="quadratic")

    first_slot = 0
    pref_agree = 0
    for a in anchors:
        p_ab = prefer_fn(a.prompt, a.response_a, a.response_b)  # 0 => A
        p_ba = prefer_fn(a.prompt, a.response_b, a.response_a)  # 0 => B
        first_slot += (p_ab == 0) + (p_ba == 0)
        consistent = p_ab != p_ba
        pref_agree += int(consistent and p_ab == a.human_preference)
    position_bias = first_slot / (2 * len(anchors)) - 0.5
    pref_agreement = pref_agree / len(anchors)

    lengths = np.array([len(a.response_a) for a in anchors], dtype=float)
    resid = np.array(judge, dtype=float) - np.array(human, dtype=float)
    verbosity = _spearman(resid, lengths)

    drift = None
    if previous_scores is not None and len(previous_scores) > 0:
        drift = population_stability_index(previous_scores, judge, bins=5)

    reasons: list[str] = []
    if kappa < min_kappa:
        reasons.append(f"kappa {kappa:.3f} < {min_kappa}")
    if abs(position_bias) > max_position_bias:
        reasons.append(f"position bias {position_bias:+.3f} exceeds ±{max_position_bias}")
    if abs(verbosity) > max_verbosity_bias:
        reasons.append(f"verbosity bias {verbosity:+.3f} exceeds ±{max_verbosity_bias}")
    if drift is not None and drift > max_drift_psi:
        reasons.append(f"score drift PSI {drift:.3f} > {max_drift_psi}")
    return CalibrationReport(
        n=len(anchors),
        agreement=agreement,
        kappa=kappa,
        preference_agreement=pref_agreement,
        position_bias=position_bias,
        verbosity_bias=verbosity,
        drift_psi=drift,
        passed=not reasons,
        reasons=tuple(reasons),
    )
