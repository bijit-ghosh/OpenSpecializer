"""Finite, explicit pipeline states and the static transition table.

The table is the single source of truth for legal moves. Anything not listed is rejected with
:class:`~openspecializer.core.errors.InvalidTransitionError` (fail-closed).
"""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType


class State(StrEnum):
    INGEST = "INGEST"
    HYGIENE = "HYGIENE"
    BASELINE_EVAL = "BASELINE_EVAL"
    ADAPT_APO = "ADAPT_APO"
    ADAPT_LORA = "ADAPT_LORA"
    ADAPT_DPO = "ADAPT_DPO"
    SHADOW_EVAL = "SHADOW_EVAL"
    GATE_REVIEW = "GATE_REVIEW"
    ROUTE_PROMOTE = "ROUTE_PROMOTE"
    MONITOR = "MONITOR"
    # Terminal states
    COMPLETED = "COMPLETED"
    ROLLED_BACK = "ROLLED_BACK"
    FAILED = "FAILED"


ADAPT_STATES: tuple[State, ...] = (State.ADAPT_APO, State.ADAPT_LORA, State.ADAPT_DPO)
TERMINAL_STATES: frozenset[State] = frozenset({State.COMPLETED, State.ROLLED_BACK, State.FAILED})

_T = State
TRANSITIONS: MappingProxyType[State, frozenset[State]] = MappingProxyType(
    {
        _T.INGEST: frozenset({_T.HYGIENE}),
        _T.HYGIENE: frozenset({_T.BASELINE_EVAL}),
        _T.BASELINE_EVAL: frozenset(ADAPT_STATES),
        _T.ADAPT_APO: frozenset({_T.ADAPT_LORA, _T.ADAPT_DPO, _T.SHADOW_EVAL}),
        _T.ADAPT_LORA: frozenset({_T.ADAPT_DPO, _T.SHADOW_EVAL}),
        _T.ADAPT_DPO: frozenset({_T.SHADOW_EVAL}),
        _T.SHADOW_EVAL: frozenset({_T.GATE_REVIEW}),
        _T.GATE_REVIEW: frozenset({_T.ROUTE_PROMOTE}),
        _T.ROUTE_PROMOTE: frozenset({_T.MONITOR}),
        _T.MONITOR: frozenset({_T.COMPLETED}),
        _T.COMPLETED: frozenset(),
        _T.ROLLED_BACK: frozenset(),
        _T.FAILED: frozenset(),
    }
)

# Every non-terminal state may always fail closed or roll back.
_ESCAPES = frozenset({State.FAILED, State.ROLLED_BACK})


def allowed_next(state: State) -> frozenset[State]:
    if state in TERMINAL_STATES:
        return frozenset()
    return TRANSITIONS[state] | _ESCAPES


def is_legal(src: State, dst: State) -> bool:
    return dst in allowed_next(src)


# Gates the Auditor must sign before entering ``dst`` (forward progress only; escapes are
# always permitted because they reduce risk).
AUDITED_TRANSITIONS: frozenset[tuple[State, State]] = frozenset(
    (src, dst) for src, dsts in TRANSITIONS.items() for dst in dsts
)
