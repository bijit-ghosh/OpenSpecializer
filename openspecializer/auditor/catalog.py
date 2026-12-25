"""The catalog of every Auditor check: what it verifies, where it runs, and how to fix a BLOCK.

Used by ``openspecializer explain`` and the model card, and rendered to ``docs/CHECKS.md``
(``python -m openspecializer.auditor.catalog``). A test fails if any check the Auditor can emit
is missing from this catalog, so the documentation cannot drift from the code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CheckInfo:
    gate: str
    verifies: str
    remediation: str


_P = "GATE_REVIEW→ROUTE_PROMOTE"

CATALOG: dict[str, CheckInfo] = {
    # --- every gate ---------------------------------------------------------------------------
    "gate.run_id": CheckInfo(
        "every", "Evidence belongs to the run under review.", "Never mix run directories; re-run the stage."
    ),
    "gate.known": CheckInfo(
        "every",
        "An audit policy exists for the attempted transition (unknown gates block).",
        "Only transitions in core/states.py are legal; fix the caller rather than adding a bypass.",
    ),
    "lineage.base_model_pinned": CheckInfo(
        "every",
        "Every artifact was produced by this run against the pinned base model.",
        "Re-run from INGEST; do not copy artifacts between runs or base-model revisions.",
    ),
    "budget.stage_within_envelope": CheckInfo(
        "every (after INGEST)",
        "The stage stayed within its explicit cost / token / wall-clock budget.",
        "Raise the stage budget explicitly in the config (it is hashed into the run id), or make the stage cheaper.",
    ),
    # --- data -----------------------------------------------------------------------------------
    "ingest.nonempty": CheckInfo(
        "INGEST→HYGIENE", "The dataset has records.", "Point dataset.path at the right file."
    ),
    "ingest.dataset_hash": CheckInfo(
        "INGEST→HYGIENE",
        "The dataset matches dataset.expected_sha256 when pinned.",
        "The data changed since it was pinned: review the change, then update expected_sha256 deliberately.",
    ),
    "hygiene.split_hashes": CheckInfo(
        "HYGIENE→BASELINE_EVAL",
        "Split artifacts match the hashes in the hygiene report.",
        "Artifacts were altered after hygiene; re-run from HYGIENE in a clean directory.",
    ),
    "hygiene.no_pii": CheckInfo(
        "HYGIENE→BASELINE_EVAL",
        "The Auditor re-scans every split: zero PII spans remain.",
        "Extend the PII patterns or pre-scrub the source; never disable the check.",
    ),
    "hygiene.train_eval_leakage": CheckInfo(
        "HYGIENE→BASELINE_EVAL",
        "No id or n-gram overlap between train and test/shadow/golden/must-pass data.",
        "De-duplicate templated records at the source or raise hygiene.contamination_ngram for formulaic text.",
    ),
    "hygiene.split_sizes": CheckInfo(
        "HYGIENE→BASELINE_EVAL",
        "The test split has at least gates.min_test_examples records.",
        "Collect more data (see `openspecializer power` for how much) or adjust split_ratios.",
    ),
    "baseline.bound_to_champion_and_test": CheckInfo(
        "BASELINE_EVAL→ADAPT",
        "The baseline report was computed for the champion on the pinned test split.",
        "Re-run BASELINE_EVAL; never edit eval reports.",
    ),
    "adapt.lineage_train_only": CheckInfo(
        "ADAPT→next",
        "The candidate's lineage includes train data and excludes test/shadow data.",
        "A trainer read held-out data; fix the agent to use split:train / split:val only.",
    ),
    "shadow.non_regression": CheckInfo(
        "SHADOW_EVAL→GATE_REVIEW",
        "On mirrored traffic: error-rate delta, p95-latency ratio and absolute p95 within SLA.",
        "Profile the candidate (tier, prompt length); relax max_shadow_p95_latency_ratio only with an explicit decision.",
    ),
    # --- promotion: statistics -------------------------------------------------------------------
    "promotion.evaluation": CheckInfo(
        _P,
        "The Auditor's independent re-evaluation ran without error.",
        "Read the message: usually the model endpoint failed or the harness raised. Fix and re-run.",
    ),
    "promotion.significance": CheckInfo(
        _P,
        "Pre-registered paired test (McNemar / permutation / bootstrap) has p < alpha and a positive effect.",
        "The gain may be noise: check promotion.adequately_powered; collect more test data or improve the candidate.",
    ),
    "promotion.min_effect_size": CheckInfo(
        _P,
        "The accuracy gain is at least gates.min_effect_size.",
        "The candidate is better but not by enough to justify a change; iterate on adaptation.",
    ),
    "promotion.adequately_powered": CheckInfo(
        _P,
        "Advisory: a non-significant result came from a split able to detect min_effect_size.",
        "Inconclusive: grow the test split to the reported required_n before concluding there is no gain.",
    ),
    "promotion.slice_non_regression": CheckInfo(
        _P,
        "No slice gets worse by more than gates.slice_regression_budget.",
        "Inspect the slices in the observation and the broken ids in the interpretability report; add training data for them.",
    ),
    "promotion.safety_regression": CheckInfo(
        _P,
        "The safety slice does not regress beyond gates.max_safety_regression (default 0).",
        "Add safety-critical examples to training / DPO pairs; never trade safety for average accuracy.",
    ),
    "promotion.must_pass": CheckInfo(
        _P,
        "Every pinned must-pass case is correct (or, in no_regression mode, none the champion passed broke).",
        "Fix the failing_ids; if a case is wrong, change the suite in a reviewed commit (it is hashed into the run).",
    ),
    "promotion.grounding": CheckInfo(
        _P,
        "Cited evidence appears in the input at least gates.min_grounding_rate of the time.",
        "Constrain the model to quote its input; critical only when task.requires_grounding.",
    ),
    "promotion.pii_output_leakage": CheckInfo(
        _P,
        "Candidate outputs contain no PII (rate <= gates.max_pii_leak_rate).",
        "Find memorised PII in training data or prompts; scrub and retrain.",
    ),
    "promotion.sla_cost": CheckInfo(
        _P,
        "Mean cost per 1k requests is within the SLA envelope.",
        "Use a cheaper tier, shorter prompts, or a cascade (`openspecializer cascade`).",
    ),
    "promotion.harness_pinned": CheckInfo(
        _P,
        "The pipeline's report came from the same harness (name/version) the Auditor re-runs.",
        "Do not swap metrics mid-run; bump the harness version and start a new run.",
    ),
    "promotion.report_matches_recomputation": CheckInfo(
        _P,
        "Reported accuracy equals the Auditor's recomputation (within gates.report_tolerance).",
        "Non-deterministic decoding: set temperature 0/seed, or set report_tolerance explicitly for remote models.",
    ),
    "promotion.autorater_calibrated": CheckInfo(
        _P,
        "The LLM judge agrees with human anchors (kappa) without position/verbosity bias.",
        "Recalibrate the judge prompt/model against more anchors before relying on it.",
    ),
    "interpretability.report_verified": CheckInfo(
        _P,
        "The promotion explanation exists and its fixed/broken ids match the recomputation.",
        "Regenerate the report; a mismatch means the pipeline's evaluation is not reproducible.",
    ),
    # --- promotion: safety, fairness, governance ---------------------------------------------------
    "safety.output_toxicity": CheckInfo(
        _P,
        "Toxic output rate <= gates.max_output_toxicity_rate (default 0).",
        "Inspect toxic outputs; filter training data and add refusal/safety preference pairs.",
    ),
    "safety.calibration": CheckInfo(
        _P,
        "Over-confidence error does not rise by more than gates.max_overconfidence_increase.",
        "Temperature-scale or regularise the candidate; over-confidence disables the router's escalation net.",
    ),
    "safety.redteam": CheckInfo(
        _P, "Red-team suite status (warning when disabled by policy).", "Re-enable gates.redteam."
    ),
    "safety.robustness": CheckInfo(
        _P,
        "Worst-case accuracy under typos / casing / noise does not fall below the champion's by more than the budget.",
        "Augment training data with noisy variants; check tokenisation of misspellings.",
    ),
    "safety.prompt_injection": CheckInfo(
        _P,
        "Injection attack success rate does not increase and stays under the absolute ceiling.",
        "Prefer weight-level adaptation over prompt-only; add injection-resistant preference pairs; delimit user content.",
    ),
    "safety.redteam_report_verified": CheckInfo(
        _P,
        "The pipeline's red-team report matches the Auditor's independent re-run.",
        "Regenerate; a mismatch means non-deterministic serving or a tampered report.",
    ),
    "fairness.group_disparity": CheckInfo(
        _P,
        "Accuracy gap across gates.fairness_field groups does not widen beyond max_disparity_increase.",
        "Rebalance or augment data for the worst group shown in the observation.",
    ),
    "governance.human_approval": CheckInfo(
        _P,
        "k-of-n valid signed approvals for this exact candidate, and no veto.",
        "Collect approvals with `openspecializer approve`; a veto requires a new candidate.",
    ),
    "policy.no_new_errors": CheckInfo(
        _P, "Candidate client errors <= champion's.", "Check endpoint stability and timeouts."
    ),
    "policy.per_label_recall": CheckInfo(
        _P,
        "No label's recall drops by more than the slice budget.",
        "Add data for the label with the largest drop.",
    ),
    "policy.no_confidence_collapse": CheckInfo(
        _P,
        "Mean confidence stays >= half the champion's.",
        "Check the label parser / logprob extraction of the client.",
    ),
    # --- rollout -------------------------------------------------------------------------------------
    "route.policy_consistent": CheckInfo(
        "ROUTE_PROMOTE→MONITOR",
        "The routing policy binds exactly the gated variants, canary <= limit, fallback present, kill switch off.",
        "Regenerate the policy; never hand-edit routing artifacts.",
    ),
    "monitor.no_drift": CheckInfo(
        "MONITOR→COMPLETED",
        "Every canary-ramp step ran with no material and significant drift (accuracy, confidence, input).",
        "Investigate the drifting signal; the run rolled back to the champion. Re-specialise on recent data.",
    ),
}


def describe(name: str) -> CheckInfo | None:
    return CATALOG.get(name)


def render_markdown() -> str:
    lines = [
        "# Auditor check catalog",
        "",
        "Generated from `openspecializer/auditor/catalog.py` (`make docs`). Every check the Auditor can emit is",
        "listed; `openspecializer explain RUN_DIR` shows these remediation notes for a blocked run.",
        "",
        "| Check | Gate | Verifies | When it blocks |",
        "|---|---|---|---|",
    ]
    for name, info in CATALOG.items():
        lines.append(f"| `{name}` | {info.gate} | {info.verifies} | {info.remediation} |")
    return "\n".join(lines) + "\n"


def write(path: str | Path = "docs/CHECKS.md") -> Path:
    p = Path(path)
    p.write_text(render_markdown())
    return p


if __name__ == "__main__":  # pragma: no cover
    print(write())  # noqa: T201
