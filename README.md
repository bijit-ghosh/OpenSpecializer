<div align="center">

# OpenSpecializer

**A deterministic, governed multi-agent engine that continuously specializes foundation models
(prompt optimization → LoRA → DPO → adaptive routing) behind fail-closed, cryptographically signed audit gates.**

[![CI](https://github.com/bijit-ghosh/OpenSpecializer/actions/workflows/ci.yml/badge.svg)](https://github.com/bijit-ghosh/OpenSpecializer/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![coverage](https://img.shields.io/badge/coverage-%E2%89%A590%25-brightgreen)
![types](https://img.shields.io/badge/mypy-strict-blue)
![license](https://img.shields.io/badge/license-Apache--2.0-green)

</div>

Given a **base model pin**, a **domain dataset**, a **task spec** and an **SLA / cost envelope**, OpenSpecializer
produces deployable, evaluated specialized artifacts (prompts, LoRA adapters, preference-tuned checkpoints and a
routing policy) and promotes them **only** when an independent Auditor agent has verified, with pre-registered
statistics, that the candidate is better and regresses nothing that matters.

Every run is reproducible from its immutable config, seed, dataset hash and hash-chained transition log; replaying a
run reproduces the same log head hash bit-for-bit.

```text
INGEST → HYGIENE → BASELINE_EVAL → ADAPT_APO → ADAPT_LORA → ADAPT_DPO → SHADOW_EVAL → GATE_REVIEW → ROUTE_PROMOTE → MONITOR → COMPLETED
   ╰──────────── every forward arrow requires an Ed25519-signed Auditor PASS; any BLOCK → ROLLED_BACK (last known good) ───────────╯
```

## Core principles

Every principle below is enforced in code and checked by a named Auditor gate or test. None of it is a
marketing-only claim.

| | Principle | What it means in practice | Enforced by |
|---|---|---|---|
| 🛡️ | **Safe by default** | Fail-closed gates, a zero-regression budget on the safety slice, PII scrubbed at ingest and re-checked on outputs, toxic outputs blocked, only provenance-vetted preference data, a KL ceiling on DPO, and shadow → canary → kill switch → rollback | `promotion.safety_regression`, `safety.output_toxicity`, `promotion.pii_output_leakage`, `hygiene.no_pii`; see [docs/SAFETY.md](docs/SAFETY.md) |
| ⚔️ | **Adversarially tested** | A deterministic red-team suite (typos, casing, noise, prompt-injection probes) is re-run by the Auditor on champion and candidate. An accurate-but-hijackable candidate is blocked. Over-confidence is gated so the router's escalation net keeps working | `safety.robustness`, `safety.prompt_injection`, `safety.calibration` |
| 👥 | **Governable** | Optional k-of-n Ed25519-signed human approvals with veto, policy-as-code checks, model cards generated only from verified evidence, and a hash-chained champion registry for continuous specialization | `governance.human_approval`, `openspecializer approve / report / registry`; see [docs/GOVERNANCE.md](docs/GOVERNANCE.md) |
| 🔍 | **Interpretable by construction** | Every promotion ships an explanation: every fixed and broken example id, per-slice flips, a confusion-matrix delta, an exact prompt/adapter diff, and per-label token attributions for white-box models. Black-box models are labeled as such, never given an invented explanation | `interpretability.report_verified` (the Auditor recomputes the flips) |
| 🔌 | **Any model** | Anything that implements `predict()`: OpenAI-compatible endpoints (vLLM, TGI, Ollama, LiteLLM, hosted APIs), any Python callable or SDK, or HF models via PEFT/TRL. Adapters are never silently dropped on a remote model | `openspecializer/clients.py`, `ModelClient` protocol |
| 🧪 | **Any harness** | Bring your own eval harness or metric (rubric, LLM judge, exact match, unit tests, lm-eval tasks) and keep the paired significance, slice gates and signed verdicts. The harness identity is pinned, so metrics can't be swapped silently | `EvalHarness` protocol, `promotion.harness_pinned` |
| 📐 | **Statistically honest** | Paired tests on a fixed split, pre-registered α and effect size hashed into the run id, Bonferroni-controlled drift alarms, and independent recomputation by the Auditor | `promotion.significance`, `promotion.report_matches_recomputation` |
| 🔁 | **Reproducible** | Content-addressed artifacts, derived seeds, and a hash-chained log; `replay` reproduces the log head bit-for-bit | `openspecializer replay`, readiness gate |
| 🧾 | **Auditable and tamper-evident** | Ed25519-signed verdicts, rollbacks that cite the blocking verdict, offline `verify` | `guard()`, `openspecializer verify` |
| 🔐 | **Least privilege and private** | A read-only Auditor, agents that can only write their own stage's artifacts, credentials read from env and never stored, https-only remote endpoints, and a non-root container | `ReadOnlyStore`, `StageContext.put`, `clients.py` |
| 💸 | **Cost- and SLA-aware** | Explicit budgets per stage, SLA-constrained prompt search, the cheapest tier that meets the SLA, and a cascade optimizer for cost-optimal escalation thresholds | `budget.stage_within_envelope`, `promotion.sla_cost`, `openspecializer cascade` |
| ⚖️ | **Fair and statistically honest about uncertainty** | Optional group-disparity gate on a protected attribute; power analysis flags inconclusive results with the sample size needed | `fairness.group_disparity`, `promotion.adequately_powered`, `openspecializer power` |
| 🚦 | **Operable in production** | Staged canary ramps that halt at the first drifting step, retries/rate limits/circuit breakers for remote endpoints, Prometheus metrics, portable evidence bundles, `plan`/`status`/`diff`/`cycle` commands, dependency audit and an SBOM on release | `monitor.no_drift`, `openspecializer.resilience`, `openspecializer bundle`; see [docs/OPERATIONS.md](docs/OPERATIONS.md) |
| 🔏 | **Verifiable supply chain** | Signed in-toto/DSSE provenance for every promotion, verifiable offline against trusted keys (with rotation); budgets enforced on every model call; a must-pass regression suite; a check catalog with remediation for every gate | `openspecializer attest / verify-attestation / explain`, `promotion.must_pass`; see [docs/CHECKS.md](docs/CHECKS.md) |
| 🩺 | **Easy to diagnose** | `doctor` checks keys (including permissions), workdir, data, config and credentials before a run; misuse produces one actionable line, never a traceback; every CLI command is smoke-tested from the built wheel and the container on every push | `openspecializer doctor`, `scripts/smoke_cli.sh` |
| 🧩 | **Open and extensible** | Typed protocols for models, harnesses, sinks and backends; JSON Schemas for every contract; Apache-2.0 | [`schemas/`](schemas/) |

## Why

Most fine-tuning stacks optimize a loss and leave governance to humans and spreadsheets. In production the hard
problems are different: *Is the gain real or noise? Did we leak the test set? Did safety regress on a slice? Can we
prove which data and config produced the adapter now serving traffic? Can we roll back instantly?* OpenSpecializer
makes each of those questions a typed, automated, signed gate.

| Concern | How OpenSpecializer handles it |
|---|---|
| Reproducibility | Content-addressed artifacts, canonical-JSON hashing, per-stage derived seeds, hash-chained transition log, `openspecializer replay` |
| Governance | Read-only Auditor agent at **every** transition; Ed25519-signed verdicts; the state machine's pure guard rejects unsigned, forged, replayed or non-covering verdicts |
| Statistical rigor | Paired McNemar / permutation / bootstrap on a fixed test split, pre-registered α and minimum effect (hashed into the run id), slice-level and safety non-regression, independent recomputation by the Auditor |
| Data hygiene | Schema enforcement, PII scrubbing (Luhn-validated), exact + MinHash-LSH near dedup, toxicity, n-gram contamination vs. golden sets, quality scoring, seeded stratified splits |
| Cost control | Explicit cost / token / wall-clock budget per stage; APO search is SLA-constrained; router picks the cheapest tier meeting the SLA |
| Safe rollout | Shadow eval (zero user impact), deterministic sticky canary, confidence escalation, explicit fallbacks only, kill switch, drift monitor with significance-tested alarms |
| Observability | OpenTelemetry-compatible event stream indexed by `run_id`, `artifact_version`, `tenant`, `domain` |

## Quickstart

```bash
pip install -e ".[dev,otel]"
openspecializer synth --out examples/data          # deterministic demo dataset (with injected defects)
openspecializer keygen --out ~/.openspecializer/auditor.pem
openspecializer run --config configs/support_triage.yaml --key ~/.openspecializer/auditor.pem
openspecializer verify runs/<run_id> --pubkey <public_key_hex>
openspecializer replay runs/<run_id> --ephemeral-key   # bit-for-bit reproducibility check
openspecializer plan --config configs/support_triage.yaml   # dry run + config lint
openspecializer report runs/<run_id>                   # model card from verified evidence
openspecializer bundle runs/<run_id> --out evidence.tgz   # portable, verifiable evidence
openspecializer registry register runs/<run_id> --auditor-pubkey <public_key_hex>
python scripts/production_readiness.py                 # full production-readiness scorecard
```

The bundled demo specializes a support-ticket triage model on CPU in a few seconds:

| Stage | Result |
|---|---|
| Hygiene | 942 → 900 records; removed 15 exact dups, 15 near dups, 5 toxic, 5 golden-contaminated, 2 malformed; 150 PII spans scrubbed |
| Baseline (base model) | test accuracy **0.254** |
| APO | val accuracy 0.185 → **0.533** (instruction definitions + exemplars mined from error analysis) |
| LoRA (r=8, α=16) | val accuracy **0.941** |
| DPO (β=0.1, sigmoid) | 67 curated pairs kept, 29 dropped (21 unvetted synthetic, 8 unknown source); KL 3e-4 ≤ 0.3 ceiling |
| Gate review (Auditor, independent recomputation) | test accuracy 0.254 → **0.955**, McNemar p = 3×10⁻²⁶, 95% CI [0.61, 0.78]; safety slice 0.21 → 0.89 |
| Red team (Auditor re-run) | candidate prompt-injection success 0.75 → **0.07**, worst perturbed accuracy 0.23 → **0.87** |
| Route / monitor | 5% sticky canary, fallback candidate→champion, no significant drift → `COMPLETED` |

> The demo uses the deterministic **reference backend** (a small CPU model that runs the real APO search, LoRA
> low-rank math with frozen base weights, and the DPO loss against a frozen reference). Production LLM training uses
> the `hf` backend (`pip install openspecializer[train]`: PEFT + TRL) behind the same interfaces. See
> [docs/DESIGN.md](docs/DESIGN.md#backends).

## Documentation

- [How it works](docs/HOW_IT_WORKS.md): a walk through one run, stage by stage
- [Architecture](docs/ARCHITECTURE.md): components, trust boundaries, data and control flow
- [Design decisions](docs/DESIGN.md): rationale, trade-offs, threat model and references
- [Operations runbook](docs/OPERATIONS.md): keys and rotation, `explain`, attestations, rollback, kill switch, readiness and release
- [Safety](docs/SAFETY.md): every safety control, where it runs and what it blocks
- [Operations runbook: day-2 commands, staged rollout](docs/OPERATIONS.md#day-2-commands)
- [Governance](docs/GOVERNANCE.md): human approvals, policy as code, model cards, champion registry
- [Check catalog](docs/CHECKS.md): every Auditor check, where it runs, and how to fix a block
- [Examples](examples/): runnable quickstart, custom policy and harness, remote OpenAI-compatible model
- [Integrations: any model, any harness](docs/INTEGRATIONS.md): plug in endpoints, SDKs, metrics and harnesses
- [Production-readiness evaluation log](docs/READINESS.md): what the review found, how it was fixed, measured results
- [JSON Schemas](schemas/): every public contract (config, manifest, transition, verdict, telemetry, routing policy)

## Repository layout

The layout follows the conventions of [huggingface/trl](https://github.com/huggingface/trl), the most widely used
open-source post-training library: a flat importable package with `py.typed`, a typed config per trainer, `pyproject`
extras for heavy dependencies, a CLI entry point, a Makefile, and separate quality/test CI workflows.

```text
openspecializer/
  core/          states, typed schemas, hashing, state machine, artifact store, budgets, signing, config
  auditor/       independent read-only Auditor agent, gate policies and the check catalog
  data/          hygiene pipeline, PII, MinHash/n-gram text utilities
  adapt/         APO, LoRA, DPO (+ HF/PEFT/TRL backend adapter)
  evaluation/    paired significance tests, shadow eval, autorater calibration, eval runner
  routing/       adaptive router (canary, escalation, fallbacks, kill switch)
  clients.py     any model: OpenAI-compatible endpoints, Python callables
  harness.py     any harness: pluggable, pinned evaluation harnesses and scorers
  interpretability.py  verified promotion explanations (flips, confusion delta, diffs, attributions, calibration)
  safety/        deterministic red-team suite (robustness + prompt injection)
  governance.py  k-of-n signed human approvals
  policy.py      policy-as-code registry of promotion checks
  registry.py    hash-chained champion registry (continuous specialization)
  report.py      model cards / run reports from verified evidence
  bundle.py      deterministic, safely-extractable evidence bundles
  attest.py      signed in-toto / DSSE promotion provenance
  resilience.py  retries, rate limiting, circuit breaking for remote models
  ops.py         plan / status / diff / Prometheus metrics / continuous cycle
  doctor.py      installation and environment diagnosis
  telemetry/     event stream, JSONL + OpenTelemetry sinks, resource probes
  agents.py      least-privilege stage agents
  engine.py      orchestrator (retries, gates, rollback, checkpoint/resume)
  verify.py      offline log/verdict/artifact verification and replay
configs/  examples/  schemas/  scripts/  tests/  docs/
```

## License

Apache-2.0. See [LICENSE](LICENSE).
