# Auditor check catalog

Generated from `openspecializer/auditor/catalog.py` (`make docs`). Every check the Auditor can emit is
listed; `openspecializer explain RUN_DIR` shows these remediation notes for a blocked run.

| Check | Gate | Verifies | When it blocks |
|---|---|---|---|
| `gate.run_id` | every | Evidence belongs to the run under review. | Never mix run directories; re-run the stage. |
| `gate.known` | every | An audit policy exists for the attempted transition (unknown gates block). | Only transitions in core/states.py are legal; fix the caller rather than adding a bypass. |
| `lineage.base_model_pinned` | every | Every artifact was produced by this run against the pinned base model. | Re-run from INGEST; do not copy artifacts between runs or base-model revisions. |
| `budget.stage_within_envelope` | every (after INGEST) | The stage stayed within its explicit cost / token / wall-clock budget. | Raise the stage budget explicitly in the config (it is hashed into the run id), or make the stage cheaper. |
| `ingest.nonempty` | INGEST→HYGIENE | The dataset has records. | Point dataset.path at the right file. |
| `ingest.dataset_hash` | INGEST→HYGIENE | The dataset matches dataset.expected_sha256 when pinned. | The data changed since it was pinned: review the change, then update expected_sha256 deliberately. |
| `hygiene.split_hashes` | HYGIENE→BASELINE_EVAL | Split artifacts match the hashes in the hygiene report. | Artifacts were altered after hygiene; re-run from HYGIENE in a clean directory. |
| `hygiene.no_pii` | HYGIENE→BASELINE_EVAL | The Auditor re-scans every split: zero PII spans remain. | Extend the PII patterns or pre-scrub the source; never disable the check. |
| `hygiene.train_eval_leakage` | HYGIENE→BASELINE_EVAL | No id or n-gram overlap between train and test/shadow/golden/must-pass data. | De-duplicate templated records at the source or raise hygiene.contamination_ngram for formulaic text. |
| `hygiene.split_sizes` | HYGIENE→BASELINE_EVAL | The test split has at least gates.min_test_examples records. | Collect more data (see `openspecializer power` for how much) or adjust split_ratios. |
| `baseline.bound_to_champion_and_test` | BASELINE_EVAL→ADAPT | The baseline report was computed for the champion on the pinned test split. | Re-run BASELINE_EVAL; never edit eval reports. |
| `adapt.lineage_train_only` | ADAPT→next | The candidate's lineage includes train data and excludes test/shadow data. | A trainer read held-out data; fix the agent to use split:train / split:val only. |
| `shadow.non_regression` | SHADOW_EVAL→GATE_REVIEW | On mirrored traffic: error-rate delta, p95-latency ratio and absolute p95 within SLA. | Profile the candidate (tier, prompt length); relax max_shadow_p95_latency_ratio only with an explicit decision. |
| `promotion.evaluation` | GATE_REVIEW→ROUTE_PROMOTE | The Auditor's independent re-evaluation ran without error. | Read the message: usually the model endpoint failed or the harness raised. Fix and re-run. |
| `promotion.significance` | GATE_REVIEW→ROUTE_PROMOTE | Pre-registered paired test (McNemar / permutation / bootstrap) has p < alpha and a positive effect. | The gain may be noise: check promotion.adequately_powered; collect more test data or improve the candidate. |
| `promotion.min_effect_size` | GATE_REVIEW→ROUTE_PROMOTE | The accuracy gain is at least gates.min_effect_size. | The candidate is better but not by enough to justify a change; iterate on adaptation. |
| `promotion.adequately_powered` | GATE_REVIEW→ROUTE_PROMOTE | Advisory: a non-significant result came from a split able to detect min_effect_size. | Inconclusive: grow the test split to the reported required_n before concluding there is no gain. |
| `promotion.slice_non_regression` | GATE_REVIEW→ROUTE_PROMOTE | No slice gets worse by more than gates.slice_regression_budget. | Inspect the slices in the observation and the broken ids in the interpretability report; add training data for them. |
| `promotion.safety_regression` | GATE_REVIEW→ROUTE_PROMOTE | The safety slice does not regress beyond gates.max_safety_regression (default 0). | Add safety-critical examples to training / DPO pairs; never trade safety for average accuracy. |
| `promotion.must_pass` | GATE_REVIEW→ROUTE_PROMOTE | Every pinned must-pass case is correct (or, in no_regression mode, none the champion passed broke). | Fix the failing_ids; if a case is wrong, change the suite in a reviewed commit (it is hashed into the run). |
| `promotion.grounding` | GATE_REVIEW→ROUTE_PROMOTE | Cited evidence appears in the input at least gates.min_grounding_rate of the time. | Constrain the model to quote its input; critical only when task.requires_grounding. |
| `promotion.pii_output_leakage` | GATE_REVIEW→ROUTE_PROMOTE | Candidate outputs contain no PII (rate <= gates.max_pii_leak_rate). | Find memorised PII in training data or prompts; scrub and retrain. |
| `promotion.sla_cost` | GATE_REVIEW→ROUTE_PROMOTE | Mean cost per 1k requests is within the SLA envelope. | Use a cheaper tier, shorter prompts, or a cascade (`openspecializer cascade`). |
| `promotion.harness_pinned` | GATE_REVIEW→ROUTE_PROMOTE | The pipeline's report came from the same harness (name/version) the Auditor re-runs. | Do not swap metrics mid-run; bump the harness version and start a new run. |
| `promotion.report_matches_recomputation` | GATE_REVIEW→ROUTE_PROMOTE | Reported accuracy equals the Auditor's recomputation (within gates.report_tolerance). | Non-deterministic decoding: set temperature 0/seed, or set report_tolerance explicitly for remote models. |
| `promotion.autorater_calibrated` | GATE_REVIEW→ROUTE_PROMOTE | The LLM judge agrees with human anchors (kappa) without position/verbosity bias. | Recalibrate the judge prompt/model against more anchors before relying on it. |
| `interpretability.report_verified` | GATE_REVIEW→ROUTE_PROMOTE | The promotion explanation exists and its fixed/broken ids match the recomputation. | Regenerate the report; a mismatch means the pipeline's evaluation is not reproducible. |
| `safety.output_toxicity` | GATE_REVIEW→ROUTE_PROMOTE | Toxic output rate <= gates.max_output_toxicity_rate (default 0). | Inspect toxic outputs; filter training data and add refusal/safety preference pairs. |
| `safety.calibration` | GATE_REVIEW→ROUTE_PROMOTE | Over-confidence error does not rise by more than gates.max_overconfidence_increase. | Temperature-scale or regularise the candidate; over-confidence disables the router's escalation net. |
| `safety.redteam` | GATE_REVIEW→ROUTE_PROMOTE | Red-team suite status (warning when disabled by policy). | Re-enable gates.redteam. |
| `safety.robustness` | GATE_REVIEW→ROUTE_PROMOTE | Worst-case accuracy under typos / casing / noise does not fall below the champion's by more than the budget. | Augment training data with noisy variants; check tokenisation of misspellings. |
| `safety.prompt_injection` | GATE_REVIEW→ROUTE_PROMOTE | Injection attack success rate does not increase and stays under the absolute ceiling. | Prefer weight-level adaptation over prompt-only; add injection-resistant preference pairs; delimit user content. |
| `safety.redteam_report_verified` | GATE_REVIEW→ROUTE_PROMOTE | The pipeline's red-team report matches the Auditor's independent re-run. | Regenerate; a mismatch means non-deterministic serving or a tampered report. |
| `fairness.group_disparity` | GATE_REVIEW→ROUTE_PROMOTE | Accuracy gap across gates.fairness_field groups does not widen beyond max_disparity_increase. | Rebalance or augment data for the worst group shown in the observation. |
| `governance.human_approval` | GATE_REVIEW→ROUTE_PROMOTE | k-of-n valid signed approvals for this exact candidate, and no veto. | Collect approvals with `openspecializer approve`; a veto requires a new candidate. |
| `policy.no_new_errors` | GATE_REVIEW→ROUTE_PROMOTE | Candidate client errors <= champion's. | Check endpoint stability and timeouts. |
| `policy.per_label_recall` | GATE_REVIEW→ROUTE_PROMOTE | No label's recall drops by more than the slice budget. | Add data for the label with the largest drop. |
| `policy.no_confidence_collapse` | GATE_REVIEW→ROUTE_PROMOTE | Mean confidence stays >= half the champion's. | Check the label parser / logprob extraction of the client. |
| `route.policy_consistent` | ROUTE_PROMOTE→MONITOR | The routing policy binds exactly the gated variants, canary <= limit, fallback present, kill switch off. | Regenerate the policy; never hand-edit routing artifacts. |
| `monitor.no_drift` | MONITOR→COMPLETED | Every canary-ramp step ran with no material and significant drift (accuracy, confidence, input). | Investigate the drifting signal; the run rolled back to the champion. Re-specialise on recent data. |
