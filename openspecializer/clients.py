"""Bring any model: adapters that implement :class:`~openspecializer.modeling.ModelClient`.

* :class:`CallableModel` wraps any Python callable (an SDK call, a local pipeline, a rules
  engine) so it can be specialized, gated, shadowed and routed like any other variant.
* :class:`OpenAICompatibleClient` speaks the ``/v1/chat/completions`` protocol served by vLLM,
  TGI, Ollama, LiteLLM and most hosted APIs. The variant's prompt (instruction + exemplars)
  becomes the system prompt and few-shot turns, so APO results transfer directly.

Governance rules hold for remote models too:

* **No silent adapter drop.** A variant that carries LoRA/DPO deltas is only served when the
  operator maps its ``variant_id`` to a served adapter model; otherwise construction raises.
* **Errors are data, not exceptions**, so router fallbacks and shadow error rates see them.
* **Resilience is explicit**: opt-in bounded retries with backoff on transient failures
  (429/5xx/timeouts, honouring ``Retry-After``), an endpoint-wide rate limiter, and a circuit
  breaker that fails fast (as error predictions) while an endpoint is down.
* **Credentials** are read from an environment variable at call time and never stored in
  artifacts, manifests or telemetry. Plain ``http`` is refused except for loopback hosts.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from openspecializer.core.errors import BackendUnavailableError, ConfigError
from openspecializer.modeling import ModelClient, Prediction, VariantSpec
from openspecializer.resilience import CircuitBreaker, RateLimiter, RetryPolicy, retry_after_seconds

Transport = Callable[[str, bytes, dict[str, str], float], dict[str, Any]]


def _http_transport(url: str, body: bytes, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310  # nosec B310
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return data
    except urllib.error.HTTPError as exc:
        # An HTTPError owns the open response; close it so failed/retried calls never leak a
        # connection. Its status code and headers (Retry-After) stay readable after close().
        exc.close()
        raise


def parse_label(text: str, labels: tuple[str, ...]) -> tuple[str, float]:
    """Map free text onto the label set. Returns (label, confidence proxy)."""
    t = text.strip().strip(".").strip().lower()
    for lab in labels:
        if t == lab.lower():
            return lab, 1.0
    hits = [lab for lab in labels if lab.lower() in t]
    if len(hits) == 1:
        return hits[0], 0.6
    return "", 0.0  # unparseable or ambiguous: scored as wrong, never guessed


@dataclass
class CallableModel:
    """Wrap ``fn(text) -> str | Prediction`` as a governed model variant."""

    spec: VariantSpec
    fn: Callable[[str], str | Prediction]

    @property
    def variant_id(self) -> str:
        return self.spec.variant_id

    def predict(self, text: str) -> Prediction:
        start = time.monotonic()
        try:
            out = self.fn(text)
        except Exception as exc:  # surfaced as data for fallbacks / shadow error rates
            return Prediction("", 0.0, (), "", 0.0, 0, 0.0, error=f"{type(exc).__name__}: {exc}")
        if isinstance(out, Prediction):
            return out
        label, conf = parse_label(out, self.spec.labels) if self.spec.labels else (out, 1.0)
        return Prediction(label, conf, (), out, (time.monotonic() - start) * 1000.0, 0, 0.0)


class OpenAICompatibleClient:
    def __init__(
        self,
        spec: VariantSpec,
        *,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout_s: float = 30.0,
        usd_per_1k_tokens: float = 0.0,
        adapter_models: Mapping[str, str] | None = None,
        seed: int | None = 0,
        transport: Transport = _http_transport,
        retry: RetryPolicy | None = None,
        rate_limiter: RateLimiter | None = None,
        breaker: CircuitBreaker | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        u = urlparse(base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ConfigError(f"invalid base_url {base_url!r}")
        if u.scheme == "http" and u.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ConfigError("plain http is only allowed for loopback endpoints; use https")
        self.spec = spec
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        if spec.lora is not None or spec.dpo is not None:
            served = (adapter_models or {}).get(spec.variant_id)
            if served is None:
                raise BackendUnavailableError(
                    f"variant {spec.variant_id} carries trained adapters but no served adapter model is "
                    "mapped for it (adapter_models); refusing to serve the base model in its place"
                )
            self.model = served
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.price = usd_per_1k_tokens
        self.seed = seed
        self.transport = transport
        self.retry = retry or RetryPolicy(max_retries=0)
        self.rate_limiter = rate_limiter
        self.breaker = breaker
        self._sleep = sleep
        self.retries_used = 0

    @property
    def variant_id(self) -> str:
        return self.spec.variant_id

    def messages(self, text: str) -> list[dict[str, str]]:
        system = self.spec.prompt.instruction.strip()
        if self.spec.labels:
            system = (
                (system + "\n" if system else "")
                + "Answer with exactly one label from: "
                + ", ".join(self.spec.labels)
            )
        msgs = [{"role": "system", "content": system}] if system else []
        for x, y in self.spec.prompt.exemplars:
            msgs += [{"role": "user", "content": x}, {"role": "assistant", "content": y}]
        msgs.append({"role": "user", "content": text})
        return msgs

    def predict(self, text: str) -> Prediction:
        payload: dict[str, Any] = {"model": self.model, "messages": self.messages(text), "temperature": 0}
        if self.seed is not None:
            payload["seed"] = self.seed
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                return Prediction(
                    "", 0.0, (), "", 0.0, 0, 0.0, error=f"missing credential env {self.api_key_env}"
                )
            headers["Authorization"] = f"Bearer {key}"
        start = time.monotonic()
        if self.breaker is not None and not self.breaker.allow():
            return Prediction(
                "", 0.0, (), "", 0.0, 0, 0.0, error="CircuitOpen: endpoint circuit breaker is open"
            )
        body = json.dumps(payload).encode("utf-8")
        try:
            data = self._call(body, headers)
            content = str(data["choices"][0]["message"]["content"])
            tokens = int(data.get("usage", {}).get("total_tokens", 0))
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            KeyError,
            IndexError,
            ValueError,
            TypeError,
        ) as exc:
            latency = (time.monotonic() - start) * 1000.0
            if self.breaker is not None:
                self.breaker.record_failure()
            return Prediction("", 0.0, (), "", latency, 0, 0.0, error=f"{type(exc).__name__}: {exc}")
        if self.breaker is not None:
            self.breaker.record_success()
        latency = (time.monotonic() - start) * 1000.0
        label, conf = parse_label(content, self.spec.labels) if self.spec.labels else (content, 1.0)
        return Prediction(label, conf, (), content, latency, tokens, self.price * tokens / 1000.0)

    def _call(self, body: bytes, headers: dict[str, str]) -> dict[str, Any]:
        """One logical request: rate-limited, with bounded retries on transient failures."""
        attempt = 0
        while True:
            if self.rate_limiter is not None:
                self.rate_limiter.acquire()
            try:
                return self.transport(self.url, body, headers, self.timeout_s)
            except Exception as exc:
                if attempt >= self.retry.max_retries or not self.retry.retryable(exc):
                    raise
                self._sleep(self.retry.delay(attempt, retry_after_seconds(exc)))
                attempt += 1
                self.retries_used += 1


def openai_compatible_factory(
    *, rate_limit_rps: float | None = None, breaker: CircuitBreaker | None = None, **kwargs: Any
) -> Callable[[VariantSpec], ModelClient]:
    """``Engine(model_factory=openai_compatible_factory(base_url=..., model=...))``.

    The rate limiter and circuit breaker are shared by every client the factory creates,
    because they protect the *endpoint*, not one variant.
    """
    limiter = RateLimiter(rate_limit_rps) if rate_limit_rps else None

    def make(spec: VariantSpec) -> ModelClient:
        return OpenAICompatibleClient(spec, rate_limiter=limiter, breaker=breaker, **kwargs)

    return make
