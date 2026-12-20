# Design decisions

## Principles

1. **Determinism over convenience.** Canonical JSON hashing, per-scope derived seeds (`derive_seed(root, *scope)`),
   canonical record ordering, deterministic tie-breaking in every search, and no wall-clock values in hashed
   records. Wall time appears only in telemetry and budgets.
2. **Fail closed.** Unknown config fields, missing budgets, missing evidence, unknown gates, exceptions inside checks,
   missing auditor keys, unavailable backends and unconfigured fallbacks are all hard errors or BLOCKs.
3. **Zero silent fallbacks.** The HF backend never quietly degrades to the reference backend; the router only follows
   declared fallback edges; shadow failures are counted; a failed GPU probe is reported as `gpu_probe_failed=1`.
4. **Separation of duties.** Agents produce, the Auditor verifies and signs, and the state machine only accepts
   signed verdicts. No component can both produce and approve.
5. **Pre-registration.** Gate criteria are part of the hashed config, so they cannot change after results are seen
   without changing the run id.
6. **Least privilege.** Agents write only artifacts stamped with their own state; the Auditor gets a store facade
   with no write methods; the container runs as a non-root user with the key mounted read-only.

## Key choices and trade-offs

| Decision | Alternatives considered | Why |
|---|---|---|
| Ed25519 signatures on verdicts | HMAC | Asymmetric keys let CI, humans and the state machine verify without being able to sign. |
| Hash-chained JSONL log + fsync | Database | Append-only, diffable, trivially verifiable offline; resume is "replay legal history". |
| `verdict_id = H(body)`, not `H(signature)` | Hash the signed envelope | Replays with a different key reproduce the same log head; the signature is still verified at every guard. |
| Paired tests (McNemar default) | Unpaired accuracy comparison | Paired designs are far more powerful on the same examples and control for item difficulty. |
| Auditor re-runs the evaluation | Trust pipeline reports | Independent verification; a separate check flags any disagreement. |
| Drift alarm = material **and** significant, family-wise α = 0.01 | Point-estimate thresholds | Measured during readiness review: point thresholds caused 13% false rollbacks; see [READINESS.md](READINESS.md). |
| Per-arm drift references | One pooled reference | A pooled reference detects the canary itself as drift. |
| Methods ordered APO → LoRA → DPO | Free order | Cheapest intervention first; heavier weight updates only build on what prompting could not fix. |
| Content-addressed store with write-once semantics | Mutable registry | Immutability makes lineage and replay trustworthy; overwriting an address with different bytes raises. |
| Pydantic v2 frozen models + exported JSON Schemas | Dataclasses | Validation at every boundary, and language-agnostic contracts in `schemas/` checked in CI. |

## Backends

The **reference backend** (`openspecializer/modeling.py`) is a hashed bag-of-words softmax classifier whose
"pretrained" weights are derived from the base-model pin. It is deliberately small so that the verification harness
runs the real algorithms on CPU in seconds:

* APO actually parses the instruction (`label: kw, kw` lines become priors) and uses exemplars (similarity-weighted
  votes), so prompt search has real, measurable effects and real cost/latency trade-offs,
* LoRA is the exact low-rank parameterisation with a frozen base and `B = 0` initialisation,
* DPO is the exact sigmoid/IPO/hinge objective against a frozen reference, with a KL ceiling.

The **HF backend** (`adapt/hf_backend.py`, `pip install openspecializer[train]`) maps the same configs onto
`peft.LoraConfig` and `trl.DPOConfig` (field names and defaults mirror TRL: `beta=0.1`, `loss_type="sigmoid"`,
`label_smoothing`). Its trainer bodies are integration points to be wired to your model loader and GPU fleet; until
then they raise, by design, rather than pretend to train. Serving any real model only requires implementing the
`ModelClient` protocol (`variant_id`, `predict → Prediction`).

## Threat model (abridged)

| Threat | Mitigation |
|---|---|
| Pipeline forges or replays an approval | Ed25519 signature, key-id pinning, (run, gate, attempt, subject-hash) binding in `guard()` |
| Log tampering or truncation in the middle | Hash chain plus seq/run/legal-history validation on resume and in `verify` |
| Artifact substitution or corruption | Content addressing; digests re-verified on every read; write-once |
| Test-set leakage into training | Lineage check (candidate must not descend from test/shadow); n-gram and id leakage scans; golden contamination filter |
| PII exfiltration | Scrub at ingest, re-scan by the Auditor, output PII check at promotion, PII-bearing DPO pairs dropped |
| Metric gaming or p-hacking | Pre-registered thresholds hashed into the run id; fixed test split; Auditor recomputation |
| Unsafe regression hidden in an average | Slice-level non-regression and a dedicated safety-slice budget (default 0) |
| Bad rollout | Shadow first, sticky low canary, explicit fallback, kill switch, significance-tested drift monitor, rollback to last known good |

Known limitations: the Auditor's signing key must live outside the pipeline's trust domain (an HSM or KMS in
production); the reference PII detector is regex-based (plug in a model-based detector for free text); significance
assumes the test split is representative of production traffic, which the shadow and monitor stages exist to
challenge.

## References

* huggingface/trl: repository layout, trainer-config conventions and DPO naming.
* Hu et al., 2021, *LoRA: Low-Rank Adaptation of Large Language Models*.
* Rafailov et al., 2023, *Direct Preference Optimization*; Azar et al., 2023 (IPO).
* Pryzant et al., 2023, *Automatic Prompt Optimization with "Gradient Descent" and Beam Search* (ProTeGi).
* McNemar, 1947; Efron & Tibshirani, 1993 (bootstrap); Holm, 1979.
* Broder, 1997 (MinHash); Brown et al., 2020 (n-gram contamination analysis).
* Zheng et al., 2023, *Judging LLM-as-a-judge* (position and verbosity bias).
