"""LoRA supervised fine-tuning.

Reference backend: exact LoRA parameterisation (Hu et al., 2021) on the reference model's
weight matrix — ``W = W0 + (alpha/r)·B·A`` with ``W0`` frozen, ``A ~ N(0, 1/r)`` seeded,
``B = 0`` at init — trained with full-batch-shuffled mini-batch SGD on cross-entropy.
The ``hf`` backend (see :mod:`openspecializer.adapt.hf_backend`) maps the same
:class:`~openspecializer.core.schemas.LoRAConfig` onto ``peft.LoraConfig`` + ``trl.SFTTrainer``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from openspecializer.core.budget import BudgetMeter
from openspecializer.core.errors import BackendUnavailableError
from openspecializer.core.schemas import LoRAConfig
from openspecializer.evaluation.runner import evaluate
from openspecializer.modeling import LowRankDelta, ReferenceModel, VariantSpec, child_rng, featurize


@dataclass(frozen=True)
class TrainResult:
    variant: VariantSpec
    history: tuple[dict[str, float], ...]
    val_accuracy: float


class LoRABackend(Protocol):
    def train(
        self,
        start: VariantSpec,
        train: Sequence[dict[str, Any]],
        val: Sequence[dict[str, Any]],
        cfg: LoRAConfig,
        *,
        seed: int,
        meter: BudgetMeter | None = None,
    ) -> TrainResult: ...


class ReferenceLoRATrainer:
    def train(
        self,
        start: VariantSpec,
        train: Sequence[dict[str, Any]],
        val: Sequence[dict[str, Any]],
        cfg: LoRAConfig,
        *,
        seed: int,
        meter: BudgetMeter | None = None,
    ) -> TrainResult:
        if not train:
            raise ValueError("LoRA requires a non-empty training split")
        model = ReferenceModel(start.model_copy(update={"lora": None}))
        labels = start.labels
        X = np.stack([featurize(r["input"]) for r in train])
        y = np.array([labels.index(r["label"]) for r in train])
        # Frozen contribution of base + prompt (+ any existing DPO delta is excluded on purpose:
        # LoRA SFT precedes DPO in the pipeline ordering).
        Z0 = np.stack([model.logits(r["input"]) for r in train])
        K, D, r = len(labels), X.shape[1], cfg.rank
        rng = child_rng(seed, "lora")
        A = rng.normal(0.0, 1.0 / np.sqrt(r), size=(r, D))
        B = np.zeros((K, r))
        scale = cfg.alpha / cfg.rank
        keep = 1.0 - cfg.dropout
        history: list[dict[str, float]] = []
        for epoch in range(cfg.epochs * 10):
            order = rng.permutation(len(train))
            losses = []
            for s in range(0, len(order), cfg.batch_size):
                idx = order[s : s + cfg.batch_size]
                xb = X[idx]
                if cfg.dropout > 0:
                    xb = xb * (rng.random(xb.shape) < keep) / keep
                h = xb @ A.T  # (b, r)
                z = Z0[idx] + scale * h @ B.T
                z = z - z.max(axis=1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(axis=1, keepdims=True)
                losses.append(float(-np.log(p[np.arange(len(idx)), y[idx]] + 1e-12).mean()))
                g = p.copy()
                g[np.arange(len(idx)), y[idx]] -= 1.0
                g /= len(idx)  # dL/dz  (b, K)
                gB = scale * g.T @ h  # (K, r)
                gA = scale * (g @ B).T @ xb  # (r, D)
                B -= cfg.learning_rate * 100 * gB
                A -= cfg.learning_rate * 100 * gA
            history.append({"epoch": float(epoch), "train_loss": float(np.mean(losses))})
            if meter is not None:
                meter.charge(tokens=len(train))
        delta = LowRankDelta.from_arrays(A, B, scale, start.base_model)
        variant = start.model_copy(update={"lora": delta})
        val_acc = evaluate(ReferenceModel(variant), val).accuracy if val else float("nan")
        return TrainResult(variant=variant, history=tuple(history), val_accuracy=val_acc)


def get_lora_backend(name: str) -> LoRABackend:
    if name == "reference":
        return ReferenceLoRATrainer()
    if name == "hf":
        from openspecializer.adapt.hf_backend import HFLoRATrainer

        return HFLoRATrainer()
    raise BackendUnavailableError(f"unknown LoRA backend {name!r}")
