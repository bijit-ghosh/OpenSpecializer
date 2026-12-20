"""Adaptive router.

Routing policy is a typed, hashable artifact. For each request the router:

1. classifies the task (pluggable classifier),
2. picks the cheapest eligible tier for that task class whose declared p95 latency and cost
   satisfy the SLA,
3. applies the canary split deterministically by ``hash(request_id)`` (sticky per request),
4. escalates to the next tier when model confidence < threshold,
5. on model error, follows **only** explicitly configured fallback edges; otherwise raises.

A kill switch instantly pins all traffic to the champion (rollback), and every decision is
returned as a :class:`RouteDecision` for telemetry.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from pydantic import Field, model_validator

from openspecializer.core.errors import RoutingError
from openspecializer.core.hashing import sha256_hex
from openspecializer.core.schemas import Frozen
from openspecializer.modeling import ModelClient, Prediction


class RouteTarget(Frozen):
    name: str
    variant_id: str
    task_classes: tuple[str, ...] = ("*",)
    p95_latency_ms: float = Field(gt=0)
    cost_per_1k_usd: float = Field(ge=0)
    order: int = Field(ge=0, description="Escalation order: lower is cheaper/smaller.")


class RoutingPolicy(Frozen):
    version: str
    champion: str  # target name
    candidate: str | None = None
    canary_weight: float = Field(default=0.0, ge=0, le=1)
    confidence_threshold: float = Field(default=0.0, ge=0, le=1)
    sla_p95_latency_ms: float = Field(gt=0)
    sla_cost_per_1k_usd: float = Field(gt=0)
    targets: tuple[RouteTarget, ...]
    fallbacks: dict[str, str] = Field(default_factory=dict)  # on error: target -> target
    kill_switch: bool = False

    @model_validator(mode="after")
    def _refs(self) -> RoutingPolicy:
        names = {t.name for t in self.targets}
        if len(names) != len(self.targets):
            raise ValueError("duplicate target names")
        refs = [
            self.champion,
            *([self.candidate] if self.candidate else []),
            *self.fallbacks,
            *self.fallbacks.values(),
        ]
        unknown = [r for r in refs if r not in names]
        if unknown:
            raise ValueError(f"policy references unknown targets: {unknown}")
        if self.canary_weight > 0 and not self.candidate:
            raise ValueError("canary_weight > 0 requires a candidate")
        # fallback graph must be acyclic
        for start in self.fallbacks:
            seen, cur = {start}, start
            while cur in self.fallbacks:
                cur = self.fallbacks[cur]
                if cur in seen:
                    raise ValueError(f"fallback cycle through {cur!r}")
                seen.add(cur)
        return self


@dataclass(frozen=True)
class RouteDecision:
    request_id: str
    task_class: str
    target: str
    arm: Literal["champion", "candidate", "killed"]
    escalations: tuple[str, ...]
    fallbacks_taken: tuple[str, ...]
    prediction: Prediction


def canary_bucket(request_id: str, policy_version: str) -> float:
    """Deterministic, sticky uniform [0,1) bucket for a request."""
    return int(sha256_hex(f"{policy_version}|{request_id}")[:12], 16) / float(16**12)


@dataclass
class Router:
    policy: RoutingPolicy
    clients: Mapping[str, ModelClient]
    classify: Callable[[str], str] = field(default=lambda _text: "*")
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        missing = [t.name for t in self.policy.targets if t.name not in self.clients]
        if missing:
            raise RoutingError(f"no client bound for targets {missing}")
        for t in self.policy.targets:
            if self.clients[t.name].variant_id != t.variant_id:
                raise RoutingError(f"target {t.name!r} bound to wrong variant (pin mismatch)")

    # -- control plane ------------------------------------------------------------------------
    def kill(self) -> None:
        with self._lock:
            self.policy = self.policy.model_copy(update={"kill_switch": True, "canary_weight": 0.0})

    def set_policy(self, policy: RoutingPolicy) -> None:
        with self._lock:
            self.policy = policy
            self.__post_init__()

    # -- data plane ---------------------------------------------------------------------------
    def _eligible(self, task_class: str) -> list[RouteTarget]:
        p = self.policy
        ts = [
            t
            for t in p.targets
            if ("*" in t.task_classes or task_class in t.task_classes)
            and t.p95_latency_ms <= p.sla_p95_latency_ms
            and t.cost_per_1k_usd <= p.sla_cost_per_1k_usd
        ]
        return sorted(ts, key=lambda t: (t.order, t.name))

    def route(self, request_id: str, text: str) -> RouteDecision:
        p = self.policy
        task_class = self.classify(text)
        if p.kill_switch:
            arm: Literal["champion", "candidate", "killed"] = "killed"
            start = p.champion
        elif p.candidate and canary_bucket(request_id, p.version) < p.canary_weight:
            arm, start = "candidate", p.candidate
        else:
            arm, start = "champion", p.champion
        eligible = self._eligible(task_class)
        names = [t.name for t in eligible]
        if start not in names:
            raise RoutingError(f"target {start!r} not eligible for class {task_class!r} under SLA")
        escalations: list[str] = []
        fallbacks: list[str] = []
        current = start
        while True:
            pred = self.clients[current].predict(text)
            if pred.error is not None:
                nxt = p.fallbacks.get(current)
                if nxt is None:
                    raise RoutingError(f"{current!r} failed ({pred.error}) and no fallback is configured")
                fallbacks.append(f"{current}->{nxt}")
                current = nxt
                continue
            if arm == "killed" or pred.confidence >= p.confidence_threshold:
                break
            i = names.index(current) if current in names else len(names)
            higher = names[i + 1 :]
            if not higher:
                break  # top tier: answer with best available, escalation exhausted (recorded)
            escalations.append(f"{current}->{higher[0]}")
            current = higher[0]
        return RouteDecision(request_id, task_class, current, arm, tuple(escalations), tuple(fallbacks), pred)
