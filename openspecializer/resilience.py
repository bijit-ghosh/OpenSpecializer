"""Resilience primitives for remote model calls: retries, rate limiting, circuit breaking.

All three are explicit and observable: a retried call reports its total latency, a
rate-limited call waits instead of failing, and an open circuit returns an *error
prediction* immediately (errors are data, so shadow error-rate gates and router fallbacks
see them). Nothing is retried or dropped silently, and nothing here changes a model's answer.
"""

from __future__ import annotations

import threading
import time
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, field

Sleep = Callable[[float], None]
Clock = Callable[[], float]


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff (no jitter, so schedules are reproducible) for transient failures."""

    max_retries: int = 3
    backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    retry_on_status: frozenset[int] = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

    def __post_init__(self) -> None:
        if self.max_retries < 0 or self.backoff_s < 0 or self.max_backoff_s < 0:
            raise ValueError("retry parameters must be non-negative")

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        base = float(min(self.max_backoff_s, self.backoff_s * 2.0**attempt))
        if retry_after is not None:
            return float(min(self.max_backoff_s, max(base, retry_after)))
        return base

    def retryable(self, exc: BaseException) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return exc.code in self.retry_on_status
        return isinstance(exc, urllib.error.URLError | TimeoutError | ConnectionError)


def retry_after_seconds(exc: BaseException) -> float | None:
    if isinstance(exc, urllib.error.HTTPError) and exc.headers is not None:
        v = exc.headers.get("Retry-After")
        try:
            return float(v) if v is not None else None
        except ValueError:
            return None
    return None


class RateLimiter:
    """Thread-safe minimum-interval limiter (``rps`` requests per second, shared per endpoint)."""

    def __init__(self, rps: float, *, clock: Clock = time.monotonic, sleep: Sleep = time.sleep) -> None:
        if rps <= 0:
            raise ValueError("rps must be > 0")
        self.interval = 1.0 / rps
        self._next = 0.0
        self._lock = threading.Lock()
        self._clock = clock
        self._sleep = sleep

    def acquire(self) -> float:
        """Block until a slot is free; returns the seconds waited."""
        with self._lock:
            now = self._clock()
            slot = max(now, self._next)
            self._next = slot + self.interval
        wait = slot - now
        if wait > 0:
            self._sleep(wait)
        return wait


@dataclass
class CircuitBreaker:
    """Opens after ``failure_threshold`` consecutive failures; half-opens after ``cooldown_s``."""

    failure_threshold: int = 5
    cooldown_s: float = 30.0
    clock: Clock = time.monotonic
    _failures: int = 0
    _opened_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.failure_threshold < 1 or self.cooldown_s < 0:
            raise ValueError("invalid circuit-breaker parameters")

    @property
    def state(self) -> str:
        with self._lock:
            return self._state_locked()

    def _state_locked(self) -> str:
        if self._opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self._opened_at >= self.cooldown_s else "open"

    def allow(self) -> bool:
        with self._lock:
            return self._state_locked() != "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold or self._state_locked() == "half_open":
                self._opened_at = self.clock()
