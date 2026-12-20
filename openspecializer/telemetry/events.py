"""Structured event stream.

Events are typed (:class:`TelemetryEvent`), sequence-numbered and indexed by ``run_id``,
``artifact_version`` and ``tenant``/``domain``. Trace / span ids are *derived* from the run
and stage so the same run always produces the same trace topology; only ``time_unix_nano``
differs between replays.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from openspecializer.core.hashing import canonical_json, sha256_hex
from openspecializer.core.schemas import EventKind, TelemetryEvent
from openspecializer.core.states import State


class Sink(Protocol):
    def emit(self, event: TelemetryEvent) -> None: ...


class MemorySink:
    def __init__(self) -> None:
        self.events: list[TelemetryEvent] = []

    def emit(self, event: TelemetryEvent) -> None:
        self.events.append(event)

    def of_kind(self, kind: EventKind) -> list[TelemetryEvent]:
        return [e for e in self.events if e.kind == kind]


class JsonlSink:
    """Append-only JSONL sink (one canonical-JSON event per line)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, event: TelemetryEvent) -> None:
        line = canonical_json(event) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def read(self) -> list[TelemetryEvent]:
        if not self.path.exists():
            return []
        return [TelemetryEvent.model_validate_json(ln) for ln in self.path.read_text().splitlines() if ln]


class OTelSink:
    """Bridges events onto OpenTelemetry spans + metrics when ``opentelemetry`` is installed.

    Uses only the stable OTel API; the application configures providers/exporters (OTLP, etc.).
    """

    def __init__(self, service_name: str = "openspecializer") -> None:
        from opentelemetry import metrics, trace

        self._tracer = trace.get_tracer(service_name)
        meter = metrics.get_meter(service_name)
        self._hist: dict[str, Any] = {}
        self._meter = meter

    def emit(self, event: TelemetryEvent) -> None:
        attrs: dict[str, Any] = {
            "openspecializer.run_id": event.run_id,
            "openspecializer.tenant": event.tenant,
            "openspecializer.domain": event.domain,
            "openspecializer.kind": event.kind.value,
            "openspecializer.seq": event.seq,
        }
        if event.artifact_version:
            attrs["openspecializer.artifact_version"] = event.artifact_version
        if event.state:
            attrs["openspecializer.state"] = event.state.value
        for k, v in event.attributes.items():
            if isinstance(v, (str, bool, int, float)):
                attrs[f"openspecializer.attr.{k}"] = v
        with self._tracer.start_as_current_span(event.name, attributes=attrs) as span:
            span.add_event(event.name, attributes=attrs, timestamp=event.time_unix_nano)
        for name, value in event.metrics.items():
            hist = self._hist.get(name)
            if hist is None:
                hist = self._hist[name] = self._meter.create_histogram(f"openspecializer.{name}")
            hist.record(value, attributes={k: v for k, v in attrs.items() if k != "openspecializer.seq"})


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    """p50/p90/p95/p99/mean/max summary used for token, cost and latency distributions."""
    if len(values) == 0:
        return {"count": 0.0}
    arr = np.asarray(values, dtype=float)
    return {
        "count": float(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


class Telemetry:
    def __init__(
        self,
        *,
        run_id: str,
        tenant: str,
        domain: str,
        sinks: Sequence[Sink],
        clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        if not sinks:
            raise ValueError("at least one telemetry sink is required (no silent drop)")
        self.run_id = run_id
        self.tenant = tenant
        self.domain = domain
        self.sinks = list(sinks)
        self._clock_ns = clock_ns
        self._seq = 0
        self._lock = threading.Lock()
        self.trace_id = sha256_hex(f"trace|{run_id}")[:32]

    def span_id(self, *scope: str) -> str:
        return sha256_hex("|".join(("span", self.run_id, *scope)))[:16]

    def emit(
        self,
        kind: EventKind,
        name: str,
        *,
        state: State | None = None,
        artifact_version: str | None = None,
        attributes: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
        span_scope: tuple[str, ...] = (),
    ) -> TelemetryEvent:
        with self._lock:
            seq = self._seq
            self._seq += 1
        event = TelemetryEvent(
            kind=kind,
            name=name,
            run_id=self.run_id,
            tenant=self.tenant,
            domain=self.domain,
            artifact_version=artifact_version,
            state=state,
            trace_id=self.trace_id,
            span_id=self.span_id(*(span_scope or ((state.value,) if state else (name,)))),
            seq=seq,
            time_unix_nano=self._clock_ns(),
            attributes=attributes or {},
            metrics={k: float(v) for k, v in (metrics or {}).items()},
        )
        for sink in self.sinks:
            sink.emit(event)  # sink failures propagate: telemetry loss is not silent
        return event
