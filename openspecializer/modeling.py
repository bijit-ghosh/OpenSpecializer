"""Model abstraction and the deterministic *reference* backend.

Real deployments plug a :class:`ModelClient` that calls an LLM (vLLM, TGI, HF transformers,
a hosted API). The reference backend implements the same contract with a small hashed
bag-of-words softmax model so that the **real algorithms** (prompt search, LoRA low-rank
updates with frozen base weights, DPO sigmoid loss against a frozen reference policy) run
end-to-end, deterministically, on CPU, inside the verification harness.

Composition of a specialized variant::

    logits(x) = (W_base + (alpha/r)·B_lora·A_lora + (1/r)·B_dpo·A_dpo) · phi(x)   # weights
              + prior(instruction)                                              # prompt
              + gamma · Σ_e sim(x, e)·onehot(y_e)                               # few-shot
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from pydantic import Field

from openspecializer.core.hashing import content_hash, derive_seed, stable_seed_from_hash
from openspecializer.core.schemas import BaseModelPin, Frozen
from openspecializer.data.text import stable_hash64, tokenize

FEATURE_DIM = 1024
FEWSHOT_GAMMA = 2.0
INSTRUCTION_WEIGHT = 1.5


class PromptSpec(Frozen):
    instruction: str = ""
    exemplars: tuple[tuple[str, str], ...] = ()  # (input, label)

    @property
    def prompt_tokens(self) -> int:
        return len(tokenize(self.instruction)) + sum(len(tokenize(x)) + 2 for x, _ in self.exemplars)


class LowRankDelta(Frozen):
    rank: int = Field(ge=1)
    scale: float
    A: tuple[tuple[float, ...], ...]  # (r, D)
    B: tuple[tuple[float, ...], ...]  # (K, r)
    base_model: BaseModelPin

    def matrix(self) -> np.ndarray:
        out: np.ndarray = self.scale * (np.asarray(self.B, dtype=float) @ np.asarray(self.A, dtype=float))
        return out

    @classmethod
    def from_arrays(cls, A: np.ndarray, B: np.ndarray, scale: float, base: BaseModelPin) -> LowRankDelta:
        return cls(
            rank=A.shape[0],
            scale=scale,
            A=tuple(tuple(float(v) for v in row) for row in A),
            B=tuple(tuple(float(v) for v in row) for row in B),
            base_model=base,
        )


class VariantSpec(Frozen):
    """Everything needed to reconstruct a specialized model, by value."""

    base_model: BaseModelPin
    labels: tuple[str, ...]
    prompt: PromptSpec = PromptSpec()
    lora: LowRankDelta | None = None
    dpo: LowRankDelta | None = None
    tier: str = "standard"

    @property
    def variant_id(self) -> str:
        return content_hash(self)[:23]


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    evidence: tuple[str, ...]
    output_text: str
    latency_ms: float
    tokens: int
    cost_usd: float
    error: str | None = None


class ModelClient(Protocol):
    @property
    def variant_id(self) -> str: ...

    def predict(self, text: str) -> Prediction: ...


# Tier economics for the reference backend (deterministic latency/cost model).
TIER_ECONOMICS: dict[str, dict[str, float]] = {  # nosec B105
    "small": {"base_ms": 20.0, "ms_per_token": 0.4, "usd_per_1k_tokens": 0.0002},
    "standard": {"base_ms": 60.0, "ms_per_token": 1.0, "usd_per_1k_tokens": 0.002},
    "large": {"base_ms": 180.0, "ms_per_token": 2.5, "usd_per_1k_tokens": 0.015},
}


def featurize(text: str) -> np.ndarray:
    toks = tokenize(text)
    v = np.zeros(FEATURE_DIM)
    feats = toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]
    for f in feats:
        h = stable_hash64(f)
        v[h % FEATURE_DIM] += 1.0 if (h >> 63) == 0 else -1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def base_weights(pin: BaseModelPin, labels: tuple[str, ...]) -> np.ndarray:
    """Deterministic 'pretrained' weights: weak label-name knowledge + seeded noise."""
    rng = np.random.default_rng(stable_seed_from_hash(pin.weights_sha256))
    W = rng.normal(0.0, 0.05, size=(len(labels), FEATURE_DIM))
    for k, label in enumerate(labels):
        W[k] += 0.8 * featurize(label.replace("_", " "))
    return W


def parse_instruction(instruction: str, labels: tuple[str, ...]) -> dict[str, list[str]]:
    """Parse ``label: kw1, kw2`` lines in a system prompt into label keyword hints."""
    hints: dict[str, list[str]] = {}
    for line in instruction.splitlines():
        if ":" not in line:
            continue
        head, _, tail = line.partition(":")
        label = head.strip().strip("-* ").lower()
        if label in labels:
            hints.setdefault(label, []).extend(t for t in tokenize(tail.replace(",", " ")) if t)
    return hints


class ReferenceModel:
    """Deterministic CPU model implementing :class:`ModelClient` for a classification task."""

    def __init__(self, spec: VariantSpec) -> None:
        self.spec = spec
        self.labels = spec.labels
        self.W = base_weights(spec.base_model, spec.labels)
        if spec.lora is not None:
            self._check_pin(spec.lora)
            self.W = self.W + spec.lora.matrix()
        if spec.dpo is not None:
            self._check_pin(spec.dpo)
            self.W = self.W + spec.dpo.matrix()
        hints = parse_instruction(spec.prompt.instruction, spec.labels)
        self.prior = np.zeros((len(self.labels), FEATURE_DIM))
        for k, label in enumerate(self.labels):
            for kw in hints.get(label, []):
                self.prior[k] += featurize(kw)
        self._ex_feats = [
            (featurize(x), self.labels.index(y)) for x, y in spec.prompt.exemplars if y in self.labels
        ]
        self.econ = TIER_ECONOMICS[spec.tier]

    def _check_pin(self, delta: LowRankDelta) -> None:
        from openspecializer.core.errors import IntegrityError

        if delta.base_model != self.spec.base_model:
            raise IntegrityError("adapter was trained against a different base-model pin")

    @property
    def variant_id(self) -> str:
        return self.spec.variant_id

    def logits(self, text: str, *, weights: np.ndarray | None = None) -> np.ndarray:
        x = featurize(text)
        W = self.W if weights is None else weights
        z: np.ndarray = W @ x + INSTRUCTION_WEIGHT * (self.prior @ x)
        for ef, k in self._ex_feats:
            z[k] += FEWSHOT_GAMMA * float(ef @ x)
        return z

    def log_probs(self, text: str, *, weights: np.ndarray | None = None) -> np.ndarray:
        z = self.logits(text, weights=weights)
        z = z - z.max()
        out: np.ndarray = z - np.log(np.exp(z).sum())
        return out

    def predict(self, text: str) -> Prediction:
        lp = self.log_probs(text)
        k = int(np.argmax(lp))
        toks = tokenize(text)
        # Evidence = input tokens that most support the chosen label (grounded by construction).
        contrib = sorted(
            {t for t in toks if t.isalpha() and len(t) > 2},
            key=lambda t: (-(float((self.W[k] + INSTRUCTION_WEIGHT * self.prior[k]) @ featurize(t))), t),
        )[:3]
        n_tokens = len(toks) + self.spec.prompt.prompt_tokens + 1
        latency = self.econ["base_ms"] + self.econ["ms_per_token"] * n_tokens
        return Prediction(
            label=self.labels[k],
            confidence=float(np.exp(lp[k])),
            evidence=tuple(contrib),
            output_text=f"{self.labels[k]}",
            latency_ms=latency,
            tokens=n_tokens,
            cost_usd=self.econ["usd_per_1k_tokens"] * n_tokens / 1000.0,
        )

    def describe(self) -> dict[str, Any]:
        return {"variant_id": self.variant_id, "tier": self.spec.tier, "labels": list(self.labels)}


def child_rng(root_seed: int, *scope: str) -> np.random.Generator:
    return np.random.default_rng(derive_seed(root_seed, *scope))
