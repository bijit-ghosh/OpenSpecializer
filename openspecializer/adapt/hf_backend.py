"""Hugging Face training backends (``pip install openspecializer[train]``).

Maps OpenSpecializer configs onto ``peft.LoraConfig`` + ``trl.SFTTrainer`` / ``trl.DPOTrainer``.
If the extra is not installed, construction raises :class:`BackendUnavailableError`; the engine
never silently falls back to the reference backend.

This module is excluded from the CPU verification harness's coverage; it is exercised by the
``integration`` test marker on GPU runners.
"""

from __future__ import annotations

from typing import Any

from openspecializer.core.errors import BackendUnavailableError


def _require() -> dict[str, Any]:
    try:
        import peft
        import torch
        import transformers
        import trl
    except ImportError as exc:
        raise BackendUnavailableError(
            "HF backend requested but 'openspecializer[train]' is not installed"
        ) from exc
    return {"torch": torch, "transformers": transformers, "peft": peft, "trl": trl}


def lora_kwargs(cfg: Any) -> dict[str, Any]:
    """Translate :class:`LoRAConfig` into ``peft.LoraConfig`` kwargs (pure, testable)."""
    return {
        "r": cfg.rank,
        "lora_alpha": cfg.alpha,
        "lora_dropout": cfg.dropout,
        "target_modules": list(cfg.target_modules),
        "task_type": "CAUSAL_LM",
        "bias": "none",
    }


def dpo_kwargs(cfg: Any) -> dict[str, Any]:
    """Translate :class:`DPOConfig` into ``trl.DPOConfig`` kwargs (pure, testable)."""
    return {
        "beta": cfg.beta,
        "loss_type": cfg.loss_type,
        "label_smoothing": cfg.label_smoothing,
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.epochs,
    }


class HFLoRATrainer:  # pragma: no cover - requires GPU stack
    def __init__(self) -> None:
        self.libs = _require()

    def train(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Wire your model loader here: load base at pinned revision, apply "
            "peft.LoraConfig(**lora_kwargs(cfg)), train with trl.SFTTrainer, save adapter, "
            "and return a TrainResult whose adapter payload hash is recorded in the manifest."
        )


class HFDPOTrainer:  # pragma: no cover - requires GPU stack
    def __init__(self) -> None:
        self.libs = _require()

    def train(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Wire trl.DPOTrainer(args=trl.DPOConfig(**dpo_kwargs(cfg)), ref_model=frozen) here."
        )
