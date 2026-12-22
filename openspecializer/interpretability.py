"""Interpretability: every promotion ships a machine-checked explanation of *what changed*.

The report answers, for reviewers and auditors:

* **Which examples flipped?** Every fixed and every broken example id (no regression is
  hidden inside an average), with per-slice counts.
* **How did the error profile move?** Confusion matrices for champion and candidate and their
  delta.
* **What exactly changed in the artifact?** A unified diff of the system prompt, exemplars
  added/removed, and adapter statistics (rank, scale, Frobenius norm of each low-rank delta).
* **What did the model learn?** For white-box models (the reference backend) the tokens with
  the largest learned contribution per label. Black-box models get an explicit
  ``supported: false`` entry instead of a fabricated explanation.

The Auditor recomputes the flip counts independently and blocks promotion if the report is
missing or inconsistent.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from typing import Any

import numpy as np

from openspecializer.evaluation.calibration import calibration_report
from openspecializer.modeling import INSTRUCTION_WEIGHT, ReferenceModel, VariantSpec, featurize


def flip_analysis(
    ids: Sequence[str],
    slices: Sequence[str],
    champion_scores: Sequence[float],
    candidate_scores: Sequence[float],
) -> dict[str, Any]:
    if not (len(ids) == len(slices) == len(champion_scores) == len(candidate_scores)):
        raise ValueError("flip analysis requires aligned sequences")
    fixed = [i for i, a, b in zip(ids, champion_scores, candidate_scores, strict=True) if b > a]
    broken = [i for i, a, b in zip(ids, champion_scores, candidate_scores, strict=True) if b < a]
    per_slice: dict[str, dict[str, int]] = {}
    for sl, a, b in zip(slices, champion_scores, candidate_scores, strict=True):
        d = per_slice.setdefault(sl, {"fixed": 0, "broken": 0, "n": 0})
        d["n"] += 1
        d["fixed"] += int(b > a)
        d["broken"] += int(b < a)
    return {
        "n": len(ids),
        "fixed": len(fixed),
        "broken": len(broken),
        "net": len(fixed) - len(broken),
        "fixed_ids": sorted(fixed),
        "broken_ids": sorted(broken),
        "per_slice": dict(sorted(per_slice.items())),
    }


def confusion(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> list[list[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    m = [[0] * (len(labels) + 1) for _ in labels]  # last column: prediction outside label set
    for g, p in zip(gold, pred, strict=True):
        if g in idx:
            m[idx[g]][idx.get(p, len(labels))] += 1
    return m


def variant_diff(champion: VariantSpec, candidate: VariantSpec) -> dict[str, Any]:
    instr = list(
        difflib.unified_diff(
            champion.prompt.instruction.splitlines(),
            candidate.prompt.instruction.splitlines(),
            fromfile="champion",
            tofile="candidate",
            lineterm="",
        )
    )
    ce, ke = set(champion.prompt.exemplars), set(candidate.prompt.exemplars)

    def adapter(name: str, spec: VariantSpec) -> dict[str, Any] | None:
        d = getattr(spec, name)
        if d is None:
            return None
        return {"rank": d.rank, "scale": d.scale, "delta_fro_norm": float(np.linalg.norm(d.matrix()))}

    return {
        "instruction_diff": instr,
        "exemplars_added": sorted(ke - ce),
        "exemplars_removed": sorted(ce - ke),
        "prompt_tokens": {
            "champion": champion.prompt.prompt_tokens,
            "candidate": candidate.prompt.prompt_tokens,
        },
        "adapters": {
            name: {"champion": adapter(name, champion), "candidate": adapter(name, candidate)}
            for name in ("lora", "dpo")
        },
        "tier": {"champion": champion.tier, "candidate": candidate.tier},
    }


def token_attributions(
    champion: VariantSpec, candidate: VariantSpec, vocabulary: Sequence[str], *, top_k: int = 5
) -> dict[str, Any]:
    """Tokens whose learned contribution to each label changed most (white-box models only)."""
    try:
        before, after = ReferenceModel(champion), ReferenceModel(candidate)
    except Exception as exc:  # pragma: no cover - only for non-reference pins
        return {"supported": False, "reason": f"{type(exc).__name__}: {exc}"}
    vocab = sorted(set(vocabulary))
    if not vocab:
        return {"supported": True, "per_label": {}}
    feats = np.stack([featurize(t) for t in vocab])  # (V, D)
    w_before = before.W + INSTRUCTION_WEIGHT * before.prior
    w_after = after.W + INSTRUCTION_WEIGHT * after.prior
    delta = (w_after - w_before) @ feats.T  # (K, V)
    per_label: dict[str, list[dict[str, float | str]]] = {}
    for k, label in enumerate(candidate.labels):
        order = sorted(range(len(vocab)), key=lambda j: (-round(float(delta[k, j]), 12), vocab[j]))
        per_label[label] = [{"token": vocab[j], "delta": round(float(delta[k, j]), 6)} for j in order[:top_k]]
    return {
        "supported": True,
        "method": "weight-delta projection onto token features",
        "per_label": per_label,
    }


def explain_promotion(
    *,
    champion: VariantSpec,
    candidate: VariantSpec,
    champion_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
    gold: Sequence[str],
    slices: Sequence[str],
    vocabulary: Sequence[str],
    white_box: bool,
    calibration_bins: int = 10,
) -> dict[str, Any]:
    if champion_eval["ids"] != candidate_eval["ids"]:
        raise ValueError("champion and candidate were evaluated on different examples")
    flips = flip_analysis(champion_eval["ids"], slices, champion_eval["correct"], candidate_eval["correct"])
    labels = list(candidate.labels)
    cm_champ = confusion(gold, champion_eval["predictions"], labels)
    cm_cand = confusion(gold, candidate_eval["predictions"], labels)
    cm_delta = [
        [b - a for a, b in zip(ra, rb, strict=True)] for ra, rb in zip(cm_champ, cm_cand, strict=True)
    ]
    attributions = (
        token_attributions(champion, candidate, vocabulary)
        if white_box
        else {"supported": False, "reason": "black-box model: weight attributions unavailable"}
    )
    worst = min(flips["per_slice"].items(), key=lambda kv: kv[1]["fixed"] - kv[1]["broken"], default=None)
    summary = [
        f"Candidate fixes {flips['fixed']} and breaks {flips['broken']} of {flips['n']} test examples "
        f"(net {flips['net']:+d}).",
    ]
    if worst is not None:
        summary.append(
            f"Weakest slice: {worst[0]!r} (fixed {worst[1]['fixed']}, broken {worst[1]['broken']} of {worst[1]['n']})."
        )
    calibration: dict[str, Any] | None = None
    if "confidences" in champion_eval and "confidences" in candidate_eval:
        cal_champ = calibration_report(
            champion_eval["confidences"], champion_eval["correct"], bins=calibration_bins
        )
        cal_cand = calibration_report(
            candidate_eval["confidences"], candidate_eval["correct"], bins=calibration_bins
        )
        calibration = {"champion": cal_champ.to_dict(), "candidate": cal_cand.to_dict()}
        summary.append(
            f"Calibration: ECE {cal_champ.ece:.3f} -> {cal_cand.ece:.3f} "
            f"(candidate {'over' if cal_cand.overconfidence > 0 else 'under'}-confident by "
            f"{abs(cal_cand.overconfidence):.3f})."
        )
    return {
        "summary": summary,
        "flips": flips,
        "calibration": calibration,
        "confusion": {"labels": labels, "champion": cm_champ, "candidate": cm_cand, "delta": cm_delta},
        "artifact_diff": variant_diff(champion, candidate),
        "attributions": attributions,
    }
