# Architecture

OpenSpecializer is a **control plane** for model specialization. It does not serve production traffic itself; it
produces versioned, signed, evaluated artifacts and a routing policy that a serving plane enforces, and it watches
that rollout until it is safe to complete.

## Component view

```mermaid
flowchart LR
    subgraph ControlPlane[Control plane: one process per run]
        CFG[RunConfig<br/>immutable, hashed → run_id]
        ENG[Engine / Orchestrator<br/>retries, budgets, rollback]
        SM[StateMachine<br/>pure guard + hash-chained log]
        subgraph Agents[Stage agents: least privilege]
            IA[Ingest] --> HA[Hygiene] --> BA[Baseline]
            BA --> APO[APO] --> LORA[LoRA] --> DPO[DPO]
            DPO --> SH[Shadow] --> GR[GateReview] --> RP[RoutePromote] --> MO[Monitor]
        end
        AUD[Auditor<br/>read-only, Ed25519 signer]
        STORE[(Artifact store<br/>content-addressed, write-once)]
        TEL[[Telemetry<br/>JSONL / OpenTelemetry]]
    end
    subgraph DataPlane[Serving plane]
        RT[Router<br/>canary · escalation · fallback · kill switch]
        M1[Champion]
        M2[Candidate]
    end
    CFG --> ENG
    ENG -->|run stage| Agents
    Agents -->|put artifacts stamped with state| STORE
    ENG -->|GateEvidence: role→hash| AUD
    AUD -->|ReadOnlyStore| STORE
    AUD -->|SignedVerdict| ENG
    ENG -->|transition + verdict| SM
    SM -->|fsync'd JSONL| LOG[(transitions.jsonl)]
    ENG --> TEL
    RP -->|RoutingPolicy artifact| RT
    RT --> M1 & M2
```

## Trust boundaries

| Component | Can read | Can write | Holds keys |
|---|---|---|---|
| Stage agent | bindings it is handed | artifacts stamped with **its own** state and run id | no |
| Engine | everything | transition log, telemetry, verdict copies | no (only the public key, via the state machine) |
| Auditor | `ReadOnlyStore` (no write methods exist) | nothing; returns a signed verdict | **Ed25519 private key** |
| StateMachine | its log | its log (append-only, hash-chained) | public key only |
| Verifier (`openspecializer verify`) | run directory | nothing | public key only |

The Auditor never receives trainer handles or the store's write API, so it cannot change weights or artifacts, and
the pipeline can never forge a PASS, because it does not hold the signing key.

## State machine

```mermaid
stateDiagram-v2
    [*] --> INGEST
    INGEST --> HYGIENE
    HYGIENE --> BASELINE_EVAL
    BASELINE_EVAL --> ADAPT_APO
    BASELINE_EVAL --> ADAPT_LORA
    BASELINE_EVAL --> ADAPT_DPO
    ADAPT_APO --> ADAPT_LORA
    ADAPT_APO --> ADAPT_DPO
    ADAPT_APO --> SHADOW_EVAL
    ADAPT_LORA --> ADAPT_DPO
    ADAPT_LORA --> SHADOW_EVAL
    ADAPT_DPO --> SHADOW_EVAL
    SHADOW_EVAL --> GATE_REVIEW
    GATE_REVIEW --> ROUTE_PROMOTE
    ROUTE_PROMOTE --> MONITOR
    MONITOR --> COMPLETED
    COMPLETED --> [*]
    note right of GATE_REVIEW
        Every non-terminal state may also go to
        FAILED (retries exhausted before promotion) or
        ROLLED_BACK (Auditor BLOCK, or failure after promotion began).
    end note
```

* The table lives in `openspecializer/core/states.py` and is the single source of truth.
* `guard()` (`core/state_machine.py`) is a pure function of `(src, dst, verdict, public key, run_id, evidence
  hashes, attempt)`. It rejects illegal edges, missing verdicts, bad signatures, unknown keys, verdicts for another
  run/gate/attempt (replay) and verdicts that do not cover exactly the presented artifacts.
* Each `TransitionRecord` contains `prev_hash` and its own `record_hash`; the file is fsync'd before in-memory state
  changes. On start-up the engine **resumes** by re-validating the whole chain and replaying legal history.
* `ROLLED_BACK` records carry the last-known-good bindings (`variant:champion`, `routing:champion_policy`) as outputs
  and, when caused by a gate, the BLOCK `verdict_id` plus the judged evidence as inputs, so the log alone explains
  every rollback.
* An exclusive advisory lock on the run directory guarantees a single writer per run.

## Artifact model

Artifacts are content-addressed: `payload_sha256` is the digest of the canonical-JSON payload, and `artifact_id` is
the digest of the manifest, which includes `parents`, `run_id`, `config_hash`, `base_model` pin and `produced_in`
state. Lineage is therefore a Merkle DAG; the Auditor checks, for example, that the candidate **descends from the
train split** and **does not descend from the test or shadow split**.

| Role | Kind | Produced in |
|---|---|---|
| `dataset:raw`, `dataset:golden` | dataset_split | INGEST |
| `split:{train,val,test,shadow}`, `hygiene:report` | dataset_split, hygiene_report | HYGIENE |
| `variant:champion`, `eval:baseline`, `routing:champion_policy` | prompt, eval_report, routing_policy | BASELINE_EVAL |
| `variant:candidate` | prompt (APO) / adapter (LoRA) / checkpoint (DPO) | ADAPT_* |
| `shadow:report` | shadow_report | SHADOW_EVAL |
| `eval:candidate`, `interpret:report`, `autorater:calibration` | eval_report | GATE_REVIEW |
| `routing:policy` | routing_policy | ROUTE_PROMOTE |
| `monitor:report` | monitor_report | MONITOR |

## Gate policies (Auditor)

| Gate | Critical checks |
|---|---|
| INGEST→HYGIENE | lineage pinned to base model; dataset non-empty; dataset hash equals the pinned `expected_sha256` |
| HYGIENE→BASELINE | split hashes match report; **zero PII** in any split (re-scanned); no id or n-gram leakage train↔test/shadow/golden; min test size; stage budget |
| BASELINE→ADAPT | baseline report bound to the champion and the test split; budget |
| ADAPT→next | candidate lineage includes train, excludes test/shadow; base pin; budget |
| SHADOW→GATE_REVIEW | users served by champion; candidate error-rate delta, p95-latency ratio and absolute p95 within SLA |
| GATE_REVIEW→ROUTE_PROMOTE | **independent re-evaluation**; paired test p < α and effect > 0; effect ≥ min effect; worst-slice delta ≥ −budget; safety-slice regression ≤ max; grounding rate; PII in outputs; SLA cost; report == recomputation; interpretability report verified; over-confidence increase ≤ max; red-team robustness and prompt-injection (independently re-run, report verified); group-fairness disparity (when configured); advisory power analysis; registered policy-as-code checks; k-of-n signed human approvals (when configured); autorater calibration (when required) |
| ROUTE_PROMOTE→MONITOR | policy targets bind exactly the gated champion/candidate variants; canary ≤ configured; candidate has a fallback; kill switch off |
| MONITOR→COMPLETED | every configured canary-ramp step executed and, in each, no drift signal that is both material **and** significant (Bonferroni, family-wise α = 0.01): accuracy drop (two-sample z-test against the arm-weighted offline reference), per-arm confidence PSI (χ² approximation), input out-of-vocabulary rate increase (Welch test) |

Any exception inside a check becomes a BLOCK with diagnostics; an unknown gate is a BLOCK.

## Telemetry

`TelemetryEvent` (see `schemas/telemetry_event.schema.json`) maps one-to-one onto an OpenTelemetry span event:
`trace_id` is derived from the run, and `span_id` from the stage (and attempt), so replays produce identical trace
topology. Event kinds: `transition`, `verdict`, `stage_metrics` (cost, tokens, wall time, CPU/RSS, GPU util/VRAM via
NVML when present), `eval`, `drift`, `routing`, `error`. Sinks: `JsonlSink` (default, append-only), `MemorySink`,
`OTelSink` (traces + histograms through the stable OTel API; the application configures OTLP exporters). A sink
failure propagates: telemetry loss is never silent.
