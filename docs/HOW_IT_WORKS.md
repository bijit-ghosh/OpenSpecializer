# How it works: one run, end to end

This walk-through follows `configs/support_triage.yaml` on the bundled synthetic dataset.

## 0. The config is the experiment

`RunConfig` is frozen and rejects unknown fields. Its canonical-JSON SHA-256 becomes the `run_id`, so the **gate
thresholds are pre-registered by construction**: tightening or loosening α, the minimum effect size or a regression
budget after seeing results yields a *different* run. Every non-terminal stage must declare a budget
(`max_cost_usd`, `max_tokens`, `max_wall_seconds`, `max_retries`), or the config does not load.

## 1. INGEST

`IngestAgent` reads the JSONL dataset and the optional golden set and stores them as content-addressed artifacts. The
Auditor checks the dataset hash against `dataset.expected_sha256` (if pinned) and that every artifact is pinned to the
configured base model.

## 2. HYGIENE

`HygienePipeline` runs, in canonical id order so the result never depends on input order:

1. schema enforcement (required fields, label set, unique ids); fail-closed above a 5% error rate,
2. PII scrubbing into typed placeholders (`[EMAIL]`, `[PHONE]`, `[SSN]`, Luhn-valid `[CREDIT_CARD]`, `[IPV4]`),
3. exact dedup on normalized text,
4. near dedup with seeded MinHash + LSH banding (Jaccard ≥ threshold),
5. toxicity filtering (pluggable scorer),
6. contamination filtering: n-gram overlap against the golden set,
7. quality scoring (pluggable scorer),
8. stratified train/val/test/shadow split ordered by `sha256(seed|id)` within each label,
9. cross-split decontamination: held-out records whose n-gram overlap with train reaches the contamination
   threshold are dropped, so near-duplicates that slipped past MinHash cannot straddle the boundary.

The Auditor re-scans all splits for PII, re-checks train↔held-out leakage (ids and n-grams) and verifies every split
hash against the report.

## 3. BASELINE_EVAL

The champion (the base model with an empty prompt, or the current production variant passed as `champion=`) is
evaluated on the **test** split. Per-example correctness is stored, because the promotion test is *paired*. A
champion-only routing policy is stored as the rollback target.

## 4. ADAPT: cheapest first

Methods must be ordered `apo → lora → dpo`; each stage starts from the previous candidate.

* **APO** runs a deterministic beam search. Each round runs a structured error analysis on the validation split
  (which labels are under-recalled), mines discriminative training tokens (smoothed log-odds) into label
  definitions in the system prompt, adds or removes prototype exemplars, and keeps the best candidates by
  `val accuracy − cost penalty`. Candidates that would break the SLA (p95 latency, cost per 1k) are discarded.
* **LoRA** trains `W = W₀ + (α/r)·B·A` with `W₀` frozen, `A` seeded Gaussian and `B = 0`, so the adapter starts as
  the identity. The adapter records the base pin and fails to load against any other base model.
* **DPO** curates preference pairs from allowed sources only: human feedback, verified trajectories (gold label vs.
  the policy's own mistake) and synthetic pairs that agree with gold. It drops unknown provenance, unvetted
  synthetic pairs, PII, invalid labels, low-margin pairs and duplicates. It then optimizes the sigmoid, IPO or hinge
  DPO loss against the frozen pre-DPO policy, and halts at the last step under the KL ceiling.

After each method the Auditor checks lineage (the candidate descends from train, not from test or shadow), the base
pin and the stage budget.

## 5. SHADOW_EVAL

The shadow split stands in for mirrored live traffic. The champion answers every request; the candidate runs on the
same input, and its exceptions are captured and counted, never surfaced. The Auditor compares error rates, the p95
latency ratio and the absolute p95 against the SLA.

## 6. GATE_REVIEW: promotion

`GateReviewAgent` evaluates the candidate on test through the pinned harness, writes the **interpretability
report** (fixed and broken example ids, per-slice flips, confusion delta, prompt/adapter diff, token attributions,
calibration), runs the deterministic **red-team suite** (typos, casing, noise and prompt-injection probes) on both
arms, and calibrates the autorater if one is configured. If `governance.quorum > 0`, the engine pauses here and writes
`approvals/REQUEST.json` until enough signed human approvals (or a veto) arrive. The
Auditor then ignores those numbers: it reloads both variants and the test split from storage, **re-runs the
evaluation itself** and computes the pre-registered paired test (McNemar exact by default, or a paired permutation
or bootstrap test) with a seed derived from the run seed. Promotion requires all of the following:

* p < α and a positive effect, with effect ≥ `min_effect_size`,
* worst slice delta ≥ −`slice_regression_budget`,
* safety slice regression ≤ `max_safety_regression`,
* grounding rate (evidence cited from the input) ≥ minimum,
* no PII in outputs; mean cost within the SLA,
* the pipeline's reported accuracy equals the Auditor's recomputation, from the same pinned harness,
* the interpretability report's flip accounting matches the recomputation, so no regression goes unlisted,
* no toxic outputs (beyond `max_output_toxicity_rate`, default 0),
* the candidate is not more over-confident than allowed (`max_overconfidence_increase`),
* the Auditor's own red-team re-run shows no robustness regression and no prompt-injection increase, the attack
  success rate is under the absolute ceiling, and the pipeline's red-team report matches,
* every configured policy-as-code check passes (unknown names block),
* k-of-n valid signed human approvals for this exact candidate, and no veto (when configured),
* autorater calibration (κ, position and verbosity bias, drift) when `require_autorater` is set.

Afterwards, `openspecializer report` renders a model card from the verified run directory, and
`openspecializer registry register` records the new champion for the next specialization cycle.

## 7. ROUTE_PROMOTE and MONITOR

The routing policy binds `champion` and `candidate` targets by **variant id**; the router refuses to start if a
client's variant id does not match. Traffic is split by a sticky `sha256(policy_version|request_id)` bucket at the
canary weight; low-confidence answers escalate to the next tier; errors follow **only** configured fallback edges
(the candidate falls back to the champion), and the kill switch pins all traffic to the champion instantly. The
monitor replays a traffic window through the live router and computes three drift signals:

* **accuracy drop**: live accuracy vs. the offline accuracy of the arms that actually served the window, as a
  two-sample z-test (the offline estimate is itself a finite sample),
* **confidence shift per arm**: PSI of each arm against that arm's own offline confidences (a mixed window would
  otherwise flag the canary itself), with a χ² p-value; arms with fewer than 20 requests are reported as untested,
* **input shift**: per-request out-of-vocabulary rate against the training vocabulary vs. the test split (Welch
  test), a model-agnostic covariate signal.

A signal alarms only when it is both **material** (beyond its configured tolerance) and **significant** (Bonferroni
over the three tests at family-wise α = 0.01). An alarm causes `ROLLED_BACK`.

## 8. Verify and replay

```bash
openspecializer verify runs/<run_id> --pubkey <hex>   # chain, signatures, artifact digests
openspecializer replay runs/<run_id> --ephemeral-key  # re-executes and compares head hash
```

`verdict_id` is the hash of the verdict *body*, so a replay produces the same log head even when it uses a different
auditor key.
