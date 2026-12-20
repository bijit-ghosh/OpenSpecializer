"""Typed error hierarchy. Every failure is explicit: there are no silent fallbacks."""

from __future__ import annotations


class OpenSpecializerError(Exception):
    """Base class for every error raised by the engine."""


class ConfigError(OpenSpecializerError):
    """The run configuration is invalid or incomplete."""


class IntegrityError(OpenSpecializerError):
    """A content hash, signature or hash-chain check failed (tampering or corruption)."""


class InvalidTransitionError(OpenSpecializerError):
    """A state transition is not permitted by the transition table."""


class GateBlockedError(OpenSpecializerError):
    """The Auditor blocked a transition. Carries the signed verdict."""

    def __init__(self, message: str, verdict: object | None = None) -> None:
        super().__init__(message)
        self.verdict = verdict


class BudgetExceededError(OpenSpecializerError):
    """A stage exceeded its explicit cost, latency or token budget."""


class RetryExhaustedError(OpenSpecializerError):
    """A stage failed more often than its bounded retry policy allows."""


class DataContractError(OpenSpecializerError):
    """A dataset record violates the declared schema."""


class BackendUnavailableError(OpenSpecializerError):
    """A requested backend (e.g. HF training) is not installed. Never silently substituted."""


class RoutingError(OpenSpecializerError):
    """No eligible route exists for a request and no explicit fallback is configured."""


class ConcurrencyError(OpenSpecializerError):
    """Another engine already holds the run directory lock."""
