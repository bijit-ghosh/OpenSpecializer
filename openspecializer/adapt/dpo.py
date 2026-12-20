"""Direct Preference Optimization (Rafailov et al., 2023).

* **Pair curation**: pairs come only from allowed sources (human feedback, verified
  trajectories, vetted synthetic). Pairs are deduplicated, PII-checked, margin-filtered and
  (for synthetic pairs) must agree with the gold label to count as vetted.
* **Training**: the policy is the current variant plus a fresh low-rank DPO delta; the
  reference policy is the frozen pre-DPO variant. Losses: ``sigmoid`` (with conservative
  label smoothing), ``ipo`` and ``hinge``, matching TRL's names. A hard KL ceiling vs. the
  reference is enforced on validation inputs; exceeding it halts training at the last
  compliant step (logged) and the step is reported, never hidden.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from openspecializer.core.budget import BudgetMeter
from openspecializer.core.errors import BackendUnavailableError
from openspecializer.core.schemas import DPOConfig
from openspecializer.data.pii import contains_pii
from openspecializer.evaluation.runner import evaluate
from openspecializer.modeling import LowRankDelta, ReferenceModel, VariantSpec, child_rng, featurize

PairSource = Literal["human", "verified_trajectory", "synthetic_vetted"]


@dataclass(frozen=True)
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    source: str
    margin: float = 1.0


@dataclass(frozen=True)
class CurationReport:
    candidates: int
    kept: int
    dropped: dict[str, int]


def curate_pairs(
    train: Sequence[dict[str, Any]],
    policy: ReferenceModel,
    cfg: DPOConfig,
    *,
    labels: Sequence[str],
) -> tuple[list[PreferencePair], CurationReport]:
    candidates: list[PreferencePair] = []
    for r in train:
        # Human-provided preferences embedded in the record.
        for pref in r.get("preferences", []) or []:
            candidates.append(
                PreferencePair(
                    r["input"],
                    pref["chosen"],
                    pref["rejected"],
                    pref.get("source", "human"),
                    float(pref.get("margin", 1.0)),
                )
            )
        # Verified trajectories: gold label preferred over the policy's own mistake.
        pred = policy.predict(r["input"]).label
        if pred != r["label"]:
            candidates.append(PreferencePair(r["input"], r["label"], pred, "verified_trajectory", 1.0))
    dropped: dict[str, int] = {}
    kept: list[PreferencePair] = []
    seen: set[tuple[str, str, str]] = set()
    gold = {r["input"]: r["label"] for r in train}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for p in candidates:
        key = (p.prompt, p.chosen, p.rejected)
        if p.source not in cfg.allowed_pair_sources:
            drop("disallowed_source")
        elif p.chosen not in labels or p.rejected not in labels or p.chosen == p.rejected:
            drop("invalid_labels")
        elif p.margin < cfg.min_pair_margin:
            drop("low_margin")
        elif p.source == "synthetic_vetted" and gold.get(p.prompt) != p.chosen:
            drop("unvetted_synthetic")
        elif contains_pii(p.prompt):
            drop("pii")
        elif key in seen:
            drop("duplicate")
        else:
            seen.add(key)
            kept.append(p)
    kept.sort(key=lambda p: (p.prompt, p.chosen, p.rejected))
    return kept, CurationReport(len(candidates), len(kept), dict(sorted(dropped.items())))


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    out: np.ndarray = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return out


def mean_kl(policy_logits: np.ndarray, ref_logits: np.ndarray) -> float:
    lp, lr = _log_softmax(policy_logits), _log_softmax(ref_logits)
    return float((np.exp(lp) * (lp - lr)).sum(axis=-1).mean())


@dataclass(frozen=True)
class DPOResult:
    variant: VariantSpec
    curation: CurationReport
    history: tuple[dict[str, float], ...]
    final_kl: float
    kl_limited: bool
    reward_accuracy: float
    val_accuracy: float


class ReferenceDPOTrainer:
    rank = 4

    def train(
        self,
        start: VariantSpec,
        train: Sequence[dict[str, Any]],
        val: Sequence[dict[str, Any]],
        cfg: DPOConfig,
        *,
        seed: int,
        meter: BudgetMeter | None = None,
    ) -> DPOResult:
        ref = ReferenceModel(start)
        labels = start.labels
        pairs, curation = curate_pairs(train, ref, cfg, labels=labels)
        if not pairs:
            # Nothing to learn is a valid, explicit outcome: identity update, reported.
            return DPOResult(start, curation, (), 0.0, False, float("nan"), evaluate(ref, val).accuracy)
        X = np.stack([featurize(p.prompt) for p in pairs])
        c = np.array([labels.index(p.chosen) for p in pairs])
        rj = np.array([labels.index(p.rejected) for p in pairs])
        Zref = np.stack([ref.logits(p.prompt) for p in pairs])
        Xval = np.stack([featurize(r["input"]) for r in val]) if val else X
        Zref_val = np.stack([ref.logits(r["input"]) for r in val]) if val else Zref
        K, D, r = len(labels), X.shape[1], self.rank
        rng = child_rng(seed, "dpo")
        A = rng.normal(0.0, 1.0 / np.sqrt(r), size=(r, D))
        B = np.zeros((K, r))
        scale = 1.0 / r
        idx = np.arange(len(pairs))
        history: list[dict[str, float]] = []
        kl_limited = False
        best = (A.copy(), B.copy())
        for epoch in range(cfg.epochs * 20):
            h = X @ A.T
            Z = Zref + scale * h @ B.T
            lp = _log_softmax(Z)
            lr = _log_softmax(Zref)
            logits = cfg.beta * ((lp[idx, c] - lr[idx, c]) - (lp[idx, rj] - lr[idx, rj]))
            if cfg.loss_type == "sigmoid":
                sig = 1.0 / (1.0 + np.exp(-logits))
                eps = cfg.label_smoothing
                loss = float(np.mean(-(1 - eps) * np.log(sig + 1e-12) - eps * np.log(1 - sig + 1e-12)))
                dlogit = -(1 - eps) * (1 - sig) + eps * sig
            elif cfg.loss_type == "ipo":
                target = 1.0 / (2.0 * cfg.beta)
                diff = logits / cfg.beta - target
                loss = float(np.mean(diff**2))
                dlogit = 2.0 * diff / cfg.beta
            else:  # hinge
                loss = float(np.mean(np.maximum(0.0, 1.0 - logits)))
                dlogit = -(logits < 1.0).astype(float)
            dlogit = dlogit / len(pairs)
            # d logits / d Z : beta * (onehot(c) - onehot(rj) - (p * 0)) through log-softmax
            p = np.exp(lp)
            onehot_c = np.eye(K)[c]
            onehot_r = np.eye(K)[rj]
            dZ = cfg.beta * dlogit[:, None] * ((onehot_c - p) - (onehot_r - p))
            gB = scale * dZ.T @ h
            gA = scale * (dZ @ B).T @ X
            A_new = A - cfg.learning_rate * 100 * gA
            B_new = B - cfg.learning_rate * 100 * gB
            kl = mean_kl(Zref_val + scale * (Xval @ A_new.T) @ B_new.T, Zref_val)
            if kl > cfg.max_kl:
                kl_limited = True
                history.append({"epoch": float(epoch), "loss": loss, "kl": kl, "halted": 1.0})
                break
            A, B = A_new, B_new
            best = (A.copy(), B.copy())
            reward_acc = float(np.mean(logits > 0))
            history.append({"epoch": float(epoch), "loss": loss, "kl": kl, "reward_accuracy": reward_acc})
            if meter is not None:
                meter.charge(tokens=len(pairs))
        A, B = best
        delta = LowRankDelta.from_arrays(A, B, scale, start.base_model)
        variant = start.model_copy(update={"dpo": delta})
        final_kl = mean_kl(Zref_val + scale * (Xval @ A.T) @ B.T, Zref_val)
        Z = Zref + scale * (X @ A.T) @ B.T
        lp = _log_softmax(Z)
        lr = _log_softmax(Zref)
        reward_acc = float(np.mean((lp[idx, c] - lr[idx, c]) - (lp[idx, rj] - lr[idx, rj]) > 0))
        val_acc = evaluate(ReferenceModel(variant), val).accuracy if val else float("nan")
        return DPOResult(variant, curation, tuple(history), final_kl, kl_limited, reward_acc, val_acc)


def get_dpo_backend(name: str) -> ReferenceDPOTrainer:
    if name == "reference":
        return ReferenceDPOTrainer()
    if name == "hf":
        from openspecializer.adapt.hf_backend import HFDPOTrainer

        return HFDPOTrainer()  # type: ignore[return-value]
    raise BackendUnavailableError(f"unknown DPO backend {name!r}")
