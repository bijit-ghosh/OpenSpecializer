"""Policy as code: named, registered promotion checks selectable from the run config.

``GatePolicy.custom_checks`` lists check *names*. The Auditor resolves each name in this
registry at review time; an unknown name is a BLOCK (fail-closed), never a skip. Each check
receives a read-only :class:`PromotionView` holding the Auditor's *own* recomputed results,
never the pipeline's reported numbers.

Register organisation-specific checks at import time::

    from openspecializer.policy import register_check, PromotionView, result

    @register_check("acme.no_escalate_regression")
    def _no_escalate_regression(v: PromotionView) -> CheckResult:
        rc = v.recall("escalate")
        ok = rc["candidate"] >= rc["champion"]
        return result("acme.no_escalate_regression", ok, candidate=rc["candidate"], champion=rc["champion"])

The fully-qualified names of the resolved functions are folded into the Auditor's policy hash
recorded in every verdict, so swapping an implementation is visible in the audit trail.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from openspecializer.core.errors import ConfigError
from openspecializer.core.schemas import CheckResult, RunConfig, Severity
from openspecializer.evaluation.runner import EvalResult

_NAME = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)+$")


@dataclass(frozen=True)
class PromotionView:
    config: RunConfig
    champion: EvalResult
    candidate: EvalResult
    test: Sequence[Mapping[str, Any]]

    @property
    def gold(self) -> list[str]:
        return [str(r[self.config.task.label_field]) for r in self.test]

    def recall(self, label: str) -> dict[str, float]:
        idx = [i for i, g in enumerate(self.gold) if g == label]
        if not idx:
            return {"champion": 1.0, "candidate": 1.0, "support": 0.0}
        champ = float(np.mean([self.champion.predictions[i] == label for i in idx]))
        cand = float(np.mean([self.candidate.predictions[i] == label for i in idx]))
        return {"champion": champ, "candidate": cand, "support": float(len(idx))}


PolicyCheck = Callable[[PromotionView], CheckResult]
_REGISTRY: dict[str, PolicyCheck] = {}


def result(
    name: str, passed: bool, message: str = "", severity: Severity = Severity.CRITICAL, **obs: Any
) -> CheckResult:
    return CheckResult(name=name, passed=passed, severity=severity, message=message, observed=obs)


def register_check(name: str) -> Callable[[PolicyCheck], PolicyCheck]:
    if not _NAME.match(name):
        raise ConfigError(f"policy check name must be dotted lowercase (e.g. 'acme.rule'): {name!r}")

    def deco(fn: PolicyCheck) -> PolicyCheck:
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not fn:
            raise ConfigError(f"policy check {name!r} is already registered to another function")
        _REGISTRY[name] = fn
        return fn

    return deco


def unregister_check(name: str) -> None:
    _REGISTRY.pop(name, None)


def get_check(name: str) -> PolicyCheck | None:
    return _REGISTRY.get(name)


def registered_checks() -> list[str]:
    return sorted(_REGISTRY)


def check_fingerprint(names: Sequence[str]) -> dict[str, str]:
    """name -> 'module.qualname' of the resolved implementation (or '<unregistered>')."""
    out = {}
    for n in names:
        fn = _REGISTRY.get(n)
        out[n] = f"{fn.__module__}.{fn.__qualname__}" if fn is not None else "<unregistered>"
    return out


# ---------------------------------------------------------------------------------------------
# Built-in policy library
# ---------------------------------------------------------------------------------------------


@register_check("policy.no_new_errors")
def _no_new_errors(v: PromotionView) -> CheckResult:
    """The candidate must not fail (client/transport errors) more often than the champion."""
    return result(
        "policy.no_new_errors",
        v.candidate.errors <= v.champion.errors,
        candidate_errors=v.candidate.errors,
        champion_errors=v.champion.errors,
    )


@register_check("policy.per_label_recall")
def _per_label_recall(v: PromotionView) -> CheckResult:
    """No label's recall may drop by more than the slice-regression budget."""
    budget = v.config.gates.slice_regression_budget
    labels = v.config.task.labels or tuple(sorted(set(v.gold)))
    drops = {lab: (r := v.recall(lab))["champion"] - r["candidate"] for lab in labels}
    worst = max(drops.values(), default=0.0)
    return result(
        "policy.per_label_recall",
        worst <= budget,
        worst_recall_drop=worst,
        drops={k: round(x, 6) for k, x in drops.items()},
        budget=budget,
    )


@register_check("policy.no_confidence_collapse")
def _no_confidence_collapse(v: PromotionView) -> CheckResult:
    """Guard downstream escalation: mean confidence must not fall below half the champion's."""
    champ = float(np.mean(v.champion.confidences)) if v.champion.confidences else 0.0
    cand = float(np.mean(v.candidate.confidences)) if v.candidate.confidences else 0.0
    return result(
        "policy.no_confidence_collapse",
        cand >= 0.5 * champ,
        candidate_mean_confidence=cand,
        champion_mean_confidence=champ,
    )
