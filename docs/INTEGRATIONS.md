# Integrations: any model, any harness

## Any model

The engine only needs a `ModelClient`: a `variant_id` property and `predict(text) -> Prediction`. You pass a
factory that builds a client for each `VariantSpec` (the base pin, prompt and adapters).

### OpenAI-compatible endpoints (vLLM, TGI, Ollama, LiteLLM, hosted APIs)

```python
from openspecializer.clients import openai_compatible_factory
from openspecializer.engine import Engine

factory = openai_compatible_factory(
    base_url="https://llm.internal.example/v1",
    model="my-base-model",
    api_key_env="LLM_API_KEY",  # read at call time; never written to artifacts or telemetry
    usd_per_1k_tokens=0.002,  # feeds the cost budgets and SLA gates
    adapter_models={},  # variant_id -> served LoRA adapter name (e.g. vLLM multi-LoRA)
)
Engine(cfg, "runs", auditor_key=key, model_factory=factory).run()
```

* The variant's instruction becomes the system prompt and its exemplars become few-shot turns, so APO optimizes the
  remote model directly.
* `temperature=0` and a fixed `seed` are sent. If the server cannot decode deterministically, set
  `gates.report_tolerance` explicitly (for example `0.01`) rather than weakening other gates.
* A variant with trained LoRA/DPO deltas is only served when you map its `variant_id` to a served adapter model.
  Otherwise construction fails: the base model is never served in the adapter's place.
* Plain `http` is refused except on loopback.

#### Resilience for production endpoints

```python
from openspecializer.resilience import CircuitBreaker, RetryPolicy
from openspecializer.harness import ScoredHarness

factory = openai_compatible_factory(
    base_url="https://llm.internal.example/v1",
    model="my-base-model",
    retry=RetryPolicy(max_retries=3, backoff_s=0.5, max_backoff_s=8),  # 408/409/425/429/5xx, timeouts
    rate_limit_rps=20,  # shared by every client the factory builds (protects the endpoint)
    breaker=CircuitBreaker(failure_threshold=5, cooldown_s=30),
)
harness = ScoredHarness(workers=8)  # concurrent, order-preserving calls; identical results
```

* Retries use exponential backoff without jitter (so schedules are reproducible) and honour `Retry-After`. Only
  transient failures are retried; a 400 or a malformed response is returned at once.
* Reported latency includes the retries, so the SLA gates see what users would see.
* An open circuit returns *error predictions* immediately. Errors are data: they count against shadow error-rate
  gates and trigger router fallbacks. Nothing is dropped silently.

### Any Python callable or SDK

```python
from openspecializer.clients import CallableModel

factory = lambda spec: CallableModel(spec, lambda text: my_sdk.classify(text, system=spec.prompt.instruction))
```

Exceptions become `Prediction.error`, which router fallbacks and shadow error rates account for.

### Hugging Face training

`pip install openspecializer[train]`. `adapt/hf_backend.py` maps `LoRAConfig` onto `peft.LoraConfig` and
`DPOConfig` onto `trl.DPOConfig`; wire its trainer bodies to your model loader and GPU runner.

## Any harness

Everything that evaluates (baseline, APO search, candidate eval and the Auditor's independent recomputation) goes
through one `EvalHarness`:

```python
from openspecializer.harness import ScoredHarness, contains_reference

harness = ScoredHarness(name="qa-contains", version="1", scorer=contains_reference)
Engine(cfg, "runs", auditor_key=key, harness=harness).run()
```

* A scorer returns a per-example score in `[0, 1]`: exact match, regex, unit-test pass, BLEU/ROUGE, or a rubric
  LLM judge (calibrate it with `evaluation.autorater.calibrate`).
* Binary scores work with the default McNemar test. For graded scores set `gates.test: permutation` or
  `bootstrap`; McNemar refuses non-binary data rather than silently binarizing it.
* For a full external harness (for example lm-evaluation-harness tasks), implement `EvalHarness.run(model, records,
  task) -> EvalResult` and return per-example scores in record order.
* The harness `name`/`version` is stamped into every eval report and checked by `promotion.harness_pinned`.

## Telemetry

`OTelSink` sends events through the OpenTelemetry API to any backend your SDK exports to (Jaeger, Tempo, Honeycomb,
Datadog, …). `JsonlSink` writes an append-only local stream.
