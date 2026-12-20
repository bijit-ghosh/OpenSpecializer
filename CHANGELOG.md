# Changelog

## 0.2.0 (2026-12-20)

* **Any model**: `clients.py` adds `OpenAICompatibleClient` (vLLM, TGI, Ollama, LiteLLM, hosted APIs) and
  `CallableModel`. APO now optimizes through the injected model, including its real latency and cost.
* **Any harness**: an `EvalHarness` protocol with `ScoredHarness` and built-in scorers. Every evaluation, including
  the Auditor's recomputation, goes through the pinned harness (`promotion.harness_pinned`).
* **Interpretability**: a verified explanation ships with every promotion (`interpretability.report_verified`).
* **Safety**: `safety.output_toxicity` gate and a new `docs/SAFETY.md`.
* `gates.report_tolerance` for remote models without deterministic decoding (default 0).

## 0.1.0 (2026-12-20)

Initial release.

* Deterministic state machine (INGEST … MONITOR) with a pure guard, hash-chained fsync'd log, checkpoint/resume,
  bounded retries and rollback to last known good.
* Independent read-only Auditor with Ed25519-signed verdicts at every forward transition, covering policy, PII,
  leakage, lineage, budgets, shadow non-regression, paired significance with independent recomputation, slice and
  safety non-regression, grounding, SLA cost, autorater calibration and drift.
* Data hygiene: schema, PII, exact and MinHash near dedup, toxicity, contamination, quality, stratified splits.
* Adaptation: APO beam search with structured error analysis; LoRA (reference and PEFT mapping); DPO with curation,
  sigmoid/IPO/hinge losses and a KL ceiling (reference and TRL mapping).
* Adaptive router: SLA-aware tiers, sticky canary, confidence escalation, explicit fallbacks and a kill switch.
* Evaluation: McNemar, paired permutation and bootstrap tests, Holm correction, PSI, exact binomial drift test,
  shadow eval, autorater calibration (weighted κ, position and verbosity bias, drift).
* Drift monitor: arm-weighted two-sample accuracy test, per-arm confidence PSI with χ² p-values, input OOV-rate
  test; material **and** significant at family-wise α = 0.01 (see docs/READINESS.md).
* Hygiene cross-split decontamination; rollback records cite the BLOCK verdict and evidence; single-writer run lock.
* OpenTelemetry-compatible telemetry, JSON Schemas for all contracts, CLI, Docker image, CI and the
  production-readiness scorecard.
