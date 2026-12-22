# Changelog

## 0.3.0 (2026-12-22)

* **Adversarial safety**: a deterministic red-team suite (`openspecializer.safety`) covering typos, casing,
  punctuation noise and prompt-injection probes. The Auditor re-runs it on champion and candidate and gates
  `safety.robustness`, `safety.prompt_injection` and `safety.redteam_report_verified`. An accurate but injectable
  prompt-only candidate is now blocked by default.
* **Calibration**: ECE, over-confidence error (OCE), Brier and reliability bins
  (`evaluation/calibration.py`); `safety.calibration` gates the OCE increase. Calibration is part of the
  interpretability report.
* **Human-in-the-loop governance**: `governance.approvers` / `governance.quorum` (hashed into the run id). The engine
  pauses before promotion (exit code 5) and `openspecializer approve` signs approvals bound to the exact candidate.
  The Auditor verifies every signature; a single valid rejection is a veto. Replay carries approvals over.
* **Policy as code**: `gates.custom_checks` selects registered checks (`openspecializer.policy`). Unknown names
  block; implementations are fingerprinted into the policy hash. Built-ins: `policy.per_label_recall`,
  `policy.no_new_errors`, `policy.no_confidence_collapse`.
* **Model cards**: `openspecializer report` (Markdown/JSON) builds reports only from verified run directories.
* **Champion registry**: an append-only, hash-chained `registry.jsonl` with evidence-gated registration against a
  pinned auditor key, stale-run protection and audited rollback. `run --registry` specialises against the current
  champion.
* **Parallel evaluation**: `ScoredHarness(workers=N)` makes concurrent, order-preserving model calls for remote
  endpoints, with results identical to a serial run.
* `verify` now checks every artifact and payload in the store, not only the final bindings.
* New contracts: `signed_approval`, `registry_entry`. New telemetry kind: `approval`. Auditor version 1.1.0.
* Readiness: two new runtime gates, `injectable_candidate_blocked` and `human_approval_quorum`. The e2e gate now
  requires every safety, interpretability and governance check and a rendered model card.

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
