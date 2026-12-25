"""Explicit per-stage cost / latency / token budgets. Exceeding any limit fails the stage."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from openspecializer.core.errors import BudgetExceededError
from openspecializer.core.schemas import StageBudget


@dataclass
class BudgetMeter:
    stage: str
    budget: StageBudget
    clock: Callable[[], float] = time.monotonic
    cost_usd: float = 0.0
    tokens: int = 0
    _start: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._start = self.clock()

    @property
    def elapsed(self) -> float:
        return self.clock() - self._start

    def charge(self, *, cost_usd: float = 0.0, tokens: int = 0) -> None:
        if cost_usd < 0 or tokens < 0:
            raise ValueError("charges must be non-negative")
        self.cost_usd += cost_usd
        self.tokens += tokens
        self.check()

    def check(self) -> None:
        b = self.budget
        if self.cost_usd > b.max_cost_usd:
            raise BudgetExceededError(f"{self.stage}: cost ${self.cost_usd:.4f} > ${b.max_cost_usd:.4f}")
        if self.tokens > b.max_tokens:
            raise BudgetExceededError(f"{self.stage}: tokens {self.tokens} > {b.max_tokens}")
        if self.elapsed > b.max_wall_seconds:
            raise BudgetExceededError(f"{self.stage}: wall {self.elapsed:.2f}s > {b.max_wall_seconds}s")

    def guard(self, client: Any) -> MeteredClient:
        """Wrap a model client so every call first checks this stage's budget (in-flight
        enforcement: a stage aborts at the next call once its deadline or spend is exceeded,
        instead of after a whole evaluation pass)."""
        return MeteredClient(client, self)

    def snapshot(self) -> dict[str, float]:
        return {"cost_usd": self.cost_usd, "tokens": float(self.tokens), "wall_seconds": self.elapsed}


class MeteredClient:
    """Budget-checking proxy for a :class:`~openspecializer.modeling.ModelClient`."""

    def __init__(self, inner: Any, meter: BudgetMeter) -> None:
        self.inner = inner
        self.meter = meter

    @property
    def variant_id(self) -> str:
        vid: str = self.inner.variant_id
        return vid

    def predict(self, text: str) -> Any:
        self.meter.check()
        return self.inner.predict(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)
