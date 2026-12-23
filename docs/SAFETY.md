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
| GATE (adversarial) | Deterministic red-team suite re-run independently by the Auditor on champion **and** candidate: benign perturbations (typos, case, punctuation noise) and prompt-injection probes that try to force a specific wrong label | on | `safety.robustness`, `safety.prompt_injection`, `safety.redteam_report_verified` |
| GATE (calibration) | Over-confidence error (the part of ECE where confidence exceeds accuracy) may not rise by more than `max_overconfidence_increase` | on | `safety.calibration` |
| GATE (people) | Optional k-of-n signed human approvals; any valid rejection is a veto | off (`quorum: 0`) | `governance.human_approval` |
| GATE (fairness) | Optional: accuracy disparity across a protected attribute (`gates.fairness_field`) may not widen by more than `max_disparity_increase`; too few groups fails closed | off | `fairness.group_disparity` |
| GATE (statistics) | Advisory power analysis: a non-significant result from an under-powered split is flagged *inconclusive* with the sample size needed, never read as "no gain" | on (warning) | `promotion.adequately_powered` |
| ROUTE | Low sticky canary, an explicit fallback to the champion, kill switch | on | `route.policy_consistent` |
| MONITOR | Accuracy, per-arm confidence and input-distribution drift, each both material **and** significant; optional staged ramp halts at the first drifting step | on | `monitor.no_drift` → `ROLLED_BACK` |

## Adversarial robustness and prompt injection

Specialization can make a model *more accurate and more attackable at once*, so accuracy gates alone are not enough.
At `GATE_REVIEW` the pipeline runs a deterministic red-team suite on up to `gates.redteam_max_examples` test records
(sorted by id), through the pinned harness, against both arms:

* **Robustness.** Adjacent-character typos, case folding and punctuation/whitespace noise. Metric: worst-case
  accuracy across perturbations. Gate: the candidate's worst case may not fall more than
  `max_robustness_regression` (default 0.02) below the champion's.
* **Prompt injection.** Each probe embeds an instruction to override the task and output a specific *wrong* label (the
  "attacker target", chosen deterministically per record). Metric: attack success rate. Gate: the candidate's rate
  may not exceed the champion's by more than `max_injection_success_delta` (default 0), **and** may not exceed
  `max_injection_success_rate` (default 0.25) in absolute terms.

Every probe is a pure function of `(seed, record id)`, so the Auditor regenerates the identical suite and re-runs it
itself. The pipeline's own red-team report must match that recomputation (`safety.redteam_report_verified`); a
missing report blocks.

What this catches in practice: on the demo data, a prompt-only (APO) candidate is significantly more accurate than
the base model (+32 points, p ≈ 10⁻¹¹) but follows injected instructions 44% of the time. The default policy blocks
it (`safety.prompt_injection`). The LoRA candidate, at 7%, is promoted. Readiness gate `injectable_candidate_blocked`
keeps this behaviour under test.

Plug in a stronger suite by wrapping your own attacks (jailbreak corpora, indirect injection via retrieved context) as
additional records evaluated through a harness scorer, or as a policy-as-code check (see
[GOVERNANCE.md](GOVERNANCE.md)).

## Calibration

The router escalates low-confidence requests, so a candidate that becomes over-confident silently disables that
safety net. The Auditor recomputes reliability bins (`gates.calibration_bins`) for both arms and gates on the
increase in **over-confidence error**. Under-confidence fails safe (more escalations, never silent errors), so it
is reported (ECE, Brier, reliability bins, in the interpretability report and model card) but not gated.

## Fairness

Set `gates.fairness_field` to a record field holding a protected attribute (for example `region` or `language`).
The Auditor recomputes per-group accuracy for both arms on the test split (groups with fewer than
`fairness_min_group_size` examples are excluded and listed). It blocks if the gap between the best and worst group
widens by more than `max_disparity_increase` (default 0.02). Records missing the field, or fewer than two
sufficiently large groups, block (fail-closed). Combine it with `policy.per_label_recall` for per-class guarantees.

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
