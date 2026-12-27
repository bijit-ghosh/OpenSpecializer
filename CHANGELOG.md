# Changelog

## 0.6.0 (2026-12-27)

Fixes:

* **CI warnings**: actions moved to `checkout@v7`, `setup-python@v7` and `upload-artifact@v7`, which removes the 12
  Node.js 20 deprecation warnings on every run (this supersedes the open Dependabot PRs).
* **Socket leaks**: the local HTTP servers used by the tests and `examples/remote_model.py` now call
  `server_close()`, and the remote client closes HTTP error responses explicitly. The suite now runs with
  `filterwarnings = ["error"]`, so any future leak or deprecation fails CI.
* **Security scan**: the low-severity bandit findings in `modeling.py` were false positives on string-keyed tier
  constants. They are gone (`TierEconomics` is now a typed dataclass), with no suppressions left behind. CI and the
  readiness scorecard now run bandit at every severity, not only high.
* **Packaging**: SPDX license metadata (PEP 639) replaces the deprecated license table and classifier. The build is
  now warning-free, and CI fails on any build warning.
* **Error messages**: misuse no longer produces tracebacks.
  * A config syntax error names the line and column, and validation errors are listed one per field with
    *did you mean* suggestions.
  * Missing, unreadable, malformed or encrypted key files, malformed public keys and non-run directories each
    produce one `error:` line.
  * `OPENSPECIALIZER_DEBUG=1` shows the traceback. Ctrl-C exits 130.
* **Untested release path**: the Release workflow had never run. CI now rehearses it on every push: a warning-free
  build, then a clean-venv install of the wheel, the SBOM, and a 48-step CLI smoke test against both the wheel and the
  container (non-root). `workflow_dispatch` allows a manual release dry run.

Features:

* **`openspecializer doctor`**: diagnoses the Python version, dependencies, the crypto self-test, the auditor key
  (loadable, owner-only permissions), workdir writability, disk space, the config, a data pre-flight, dataset hash
  pinning, and credentials. Each problem comes with its fix, and any failure exits 1.
* **`plan` pre-flights data**: a missing, empty or malformed dataset, golden or must-pass file, or a mismatched pinned
  hash is reported before the run starts. The dataset hash is printed so it can be pinned. `plan` gains `--base-dir`.
* **`scripts/smoke_cli.sh`**: an end-to-end smoke test of every command, with exact exit codes, runnable against any
  installed build or container image (`IMAGE=...`).

## 0.5.0 (2026-12-25)

* **In-flight budget enforcement**: every model call in a stage goes through a budget-checking proxy
  (`BudgetMeter.guard`). A stage past its wall-clock, cost or token budget fails at the next call, not after a whole
  evaluation pass, which caps the damage from a slow or stuck remote endpoint.
* **Must-pass regression suite**: `dataset.must_pass_path` plus `gates.must_pass_mode` (`all` | `no_regression`).
  The Auditor re-runs pinned critical cases and blocks on any failure (`promotion.must_pass`). The suite is
  decontaminated from training like the golden set; a malformed or duplicate suite fails at INGEST.
* **Check catalog and `explain`**: every Auditor check has a documented purpose, gate and remediation
  (`openspecializer/auditor/catalog.py`, rendered to `docs/CHECKS.md` by `make docs`). A test fails if a check is
  missing from it. `openspecializer explain RUN_DIR` lists each BLOCK/WARN with the fix; model cards gain a
  *How to fix* section.
* **Signed provenance**: `openspecializer attest` emits an in-toto Statement in a DSSE envelope (Ed25519) over the
  promoted artifacts' SHA-256 digests. `verify-attestation` checks it against trusted keys, optionally against the
  run directory's bytes, and with `--require-promoted` exits 6 for a run that was not promoted. Unverifiable runs are
  never attested.
* **Auditor key rotation**: `verify --pubkey`, `verify-attestation --pubkey` and `registry register --auditor-pubkey`
  accept a comma-separated trusted key set.
* **Examples**: `examples/quickstart.py`, `examples/custom_policy_and_harness.py` and `examples/remote_model.py`
  (with a self-contained OpenAI-compatible server). All three run in the test suite.
* **Backward compatibility**: the v0.1.0 and v0.3.0 shipped configs are test fixtures and must keep loading.

## 0.4.0 (2026-12-23)

* **Staged rollout**: `monitor.ramp` (for example `[0.05, 0.25, 0.5]`) serves the monitoring window in steps of
  increasing canary weight with sticky bucketing. It halts at the first drifting step. The Auditor re-judges every
  step and refuses an incomplete ramp. The agent and the Auditor share one drift rule (`evaluation/drift.py`),
  Bonferroni over tests × steps.
* **Fairness**: `gates.fairness_field` enables `fairness.group_disparity`, which blocks a widening accuracy gap
  across a protected attribute. Too few groups or a missing field fails closed.
* **Statistical power**: `promotion.adequately_powered` (advisory) flags non-significant results from under-powered
  test splits as inconclusive, with the required n and the minimum detectable effect. Also `openspecializer power`
  for planning.
* **Resilient remote models**: `RetryPolicy` (backoff, `Retry-After`, transient failures only), an
  endpoint-wide `RateLimiter` and a `CircuitBreaker` that fails fast as error predictions
  (`openspecializer.resilience`).
* **Cascade optimizer**: `routing.cascade.optimize_cascade` and `openspecializer cascade` choose the cost-optimal
  escalation threshold under an explicit accuracy budget, with the Pareto frontier.
* **Evidence bundles**: `openspecializer bundle` writes deterministic, byte-identical `.tar.gz` bundles with a
  per-file digest manifest. Safe extraction rejects traversal, links, unexpected paths and digest mismatches.
  `verify` accepts bundles.
* **Operator commands**: `plan` (dry run and config lint; exit 1 on problems), `status`, `diff`, `metrics`
  (Prometheus text exposition) and `cycle` (one continuous-specialization step against the registry).
* **Supply chain**: a `pip-audit` CI job; releases run `pip-audit` and attach a CycloneDX SBOM and `SHA256SUMS`.
* The CLI exits cleanly on a closed pipe.
* Readiness: two new runtime gates, `staged_rollout_halts_on_drift` and `evidence_bundle_roundtrip` (16 gates in
  total).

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
