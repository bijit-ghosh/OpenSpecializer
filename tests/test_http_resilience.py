"""Real-HTTP resilience: retries over a live socket, Retry-After, and no leaked connections."""

from __future__ import annotations

import gc
import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from openspecializer.clients import OpenAICompatibleClient
from openspecializer.modeling import VariantSpec
from openspecializer.resilience import CircuitBreaker, RetryPolicy

LABELS = ("billing", "shipping")


class _Flaky:
    """Fails the first ``failures`` requests with ``status`` (+ Retry-After), then answers."""

    def __init__(self, failures: int, status: int = 503) -> None:
        self.calls = 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: object) -> None: ...

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                outer.calls += 1
                if outer.calls <= failures:
                    body = b'{"error": "busy"}'
                    self.send_response(status)
                    self.send_header("Retry-After", "0.25")
                else:
                    body = json.dumps({"choices": [{"message": {"content": "billing"}}]}).encode()
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def spec(cfg):
    return VariantSpec(base_model=cfg.base_model, labels=LABELS)


def _client(spec, srv, **kw):
    slept: list[float] = []
    c = OpenAICompatibleClient(spec, base_url=srv.url, model="m", sleep=slept.append, **kw)
    return c, slept


def _no_resource_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
        gc.collect()
    leaks = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaks, [str(w.message) for w in leaks]
    return out


def test_retries_transient_http_errors_and_honours_retry_after(spec):
    srv = _Flaky(failures=2)
    try:
        c, slept = _client(spec, srv, retry=RetryPolicy(max_retries=3, backoff_s=0.01))
        p = _no_resource_warnings(lambda: c.predict("refund"))
    finally:
        srv.close()
    assert p.error is None and p.label == "billing"
    assert srv.calls == 3 and c.retries_used == 2
    assert slept == [0.25, 0.25]  # server's Retry-After wins over the exponential backoff


def test_exhausted_retries_are_data_and_release_connections(spec):
    srv = _Flaky(failures=100)
    try:
        c, _ = _client(spec, srv, retry=RetryPolicy(max_retries=2, backoff_s=0.0))
        p = _no_resource_warnings(lambda: [c.predict("x") for _ in range(5)][-1])
    finally:
        srv.close()
    assert p.error is not None and p.error.startswith("HTTPError") and "503" in p.error
    assert srv.calls == 15  # 5 calls x (1 + 2 retries)


def test_non_retryable_status_fails_fast(spec):
    srv = _Flaky(failures=100, status=400)
    try:
        c, slept = _client(spec, srv, retry=RetryPolicy(max_retries=3, backoff_s=0.0))
        p = _no_resource_warnings(lambda: c.predict("x"))
    finally:
        srv.close()
    assert "400" in (p.error or "") and srv.calls == 1 and slept == []


def test_breaker_opens_on_a_failing_endpoint_and_stops_traffic(spec):
    srv = _Flaky(failures=100, status=500)
    now = [0.0]
    breaker = CircuitBreaker(failure_threshold=3, cooldown_s=30.0, clock=lambda: now[0])
    try:
        c, _ = _client(spec, srv, retry=RetryPolicy(max_retries=0), breaker=breaker)
        errors = _no_resource_warnings(lambda: [c.predict("x").error for _ in range(6)])
    finally:
        srv.close()
    assert srv.calls == 3  # the last three never reached the endpoint
    assert all(e and e.startswith("CircuitOpen") for e in errors[3:])
