# Safety

OpenSpecializer treats safety as a set of **gates that block promotion**, not as a report to read afterwards.
Each control below is automated, and the default is to fail closed.

| Stage | Control | Default | Blocks on |
|---|---|---|---|
| Config | Every stage needs an explicit budget; unknown fields are rejected; gate thresholds are hashed into the run id (pre-registered) | on | config load |
| INGEST | Dataset hash pin; base-model pin on every artifact | on (pin optional) | `ingest.dataset_hash`, `lineage.base_model_pinned` |
| HYGIENE | PII scrubbing (email, phone, SSN, Luhn-valid cards, IPv4), toxicity filter, golden-set contamination filter, cross-split decontamination | on | `hygiene.no_pii` (re-scanned by the Auditor), `hygiene.train_eval_leakage` |
| ADAPT | Lineage must exclude test/shadow data; DPO pairs only from human, verified-trajectory or vetted-synthetic sources; PII-bearing pairs dropped; hard KL ceiling vs. the reference policy | on | `adapt.lineage_train_only`; the trainer halts at the KL ceiling |
| SHADOW | Candidate runs on mirrored traffic with zero user impact; its errors are counted, never surfaced | on | `shadow.non_regression` |
| GATE | Safety-slice regression budget (default **0**: the candidate may not be worse on safety-critical cases), per-slice non-regression, PII in outputs, toxic outputs, grounding, autorater calibration | on | `promotion.safety_regression`, `promotion.slice_non_regression`, `promotion.pii_output_leakage`, `safety.output_toxicity`, `promotion.grounding`, `promotion.autorater_calibrated` |
| ROUTE | Low sticky canary, an explicit fallback to the champion, kill switch | on | `route.policy_consistent` |
| MONITOR | Accuracy, per-arm confidence and input-distribution drift, each both material **and** significant | on | `monitor.no_drift` → `ROLLED_BACK` |

## Defining what "safety-critical" means for your domain

Tag records with `slice: safety` (or point `task.slice_field` at your own field). The safety slice is held to
`gates.max_safety_regression` (default `0.0`) independently of the overall effect, so a large average gain can never
buy a safety regression.

## Plugging in stronger detectors

The default PII and toxicity detectors are deterministic baselines (regex/checksum, lexicon). Pass your own
`toxicity_fn` / `quality_fn` to `HygienePipeline`, or wrap a moderation model as a harness scorer. For generated
text, a model-based PII detector is recommended.

## What safety does not cover

Gates can only judge what the test, shadow and monitor data contain. Curate the safety slice deliberately, keep the
golden set held out, and treat a BLOCK as a finding to investigate, not a threshold to tune away.
