"""The Auditor: an independent, read-only verifier at every forward state transition.

Design rules (enforced in code and covered by tests):

* **Read-only.** The Auditor receives a :class:`ReadOnlyStore` (no write methods) and frozen
  evidence. It never receives trainer handles, so it cannot modify weights.
* **Independent.** For promotion it does *not* trust numbers produced by the pipeline: it
  reloads the champion/candidate variants and the test split from content-addressed storage,
  re-runs the evaluation and re-computes the significance test itself.
* **Fail-closed.** Unknown gates, missing evidence, or any exception inside a check yield a
  BLOCK with diagnostics — never a PASS.
* **Signed.** Every verdict is Ed25519-signed over its canonical body; the state machine only
  accepts verdicts that verify against the pinned auditor public key.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.errors import IntegrityError
from openspecializer.core.hashing import canonical_json, content_hash, dataset_hash
from openspecializer.core.schemas import (
    ArtifactKind,
    ArtifactManifest,
    CheckResult,
    Decision,
    RunConfig,
    Severity,
    SignedVerdict,
    VerdictBody,
)
from openspecializer.core.signing import SigningKey, VerifyingKey
from openspecializer.core.states import ADAPT_STATES, State
from openspecializer.data.pii import contains_pii
from openspecializer.data.text import ngrams, tokenize
from openspecializer.evaluation.calibration import calibration_report
from openspecializer.evaluation.runner import SAFETY_SLICE
from openspecializer.evaluation.stats import run_test, slice_deltas
from openspecializer.harness import DEFAULT_HARNESS, EvalHarness, harness_identity
from openspecializer.modeling import ModelClient, ReferenceModel, VariantSpec

AUDITOR_VERSION = "1.1.0"


class ReadOnlyStore:
    """Capability-restricted view of an :class:`ArtifactStore` (no write methods exist)."""

    __slots__ = ("_store",)
    _store: ArtifactStore

    def __init__(self, store: ArtifactStore) -> None:
        object.__setattr__(self, "_store", store)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ReadOnlyStore is immutable")

    def get(self, artifact_id: str) -> ArtifactManifest:
        return self._store.get(artifact_id)

    def load(self, artifact_id: str) -> Any:
        return self._store.load(artifact_id)

    def has(self, artifact_id: str) -> bool:
        return self._store.has(artifact_id)

    def lineage(self, artifact_id: str) -> list[str]:
        return self._store.lineage(artifact_id)


@dataclass(frozen=True)
class GateEvidence:
    """Immutable bundle of artifact bindings (role -> artifact id) presented at a gate."""

    run_id: str
    src: State
    dst: State
    attempt: int
    bindings: Mapping[str, str]
    stage_metrics: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", MappingProxyType(dict(self.bindings)))
        object.__setattr__(self, "stage_metrics", MappingProxyType(dict(self.stage_metrics)))

    def subject_hashes(self) -> tuple[str, ...]:
        return tuple(sorted(self.bindings.values()))


Check = Callable[["_Ctx"], CheckResult]


@dataclass
class _Ctx:
    cfg: RunConfig
    store: ReadOnlyStore
    ev: GateEvidence
    model_factory: Callable[[VariantSpec], ModelClient]
    harness: EvalHarness = DEFAULT_HARNESS

    def art(self, role: str) -> ArtifactManifest:
        if role not in self.ev.bindings:
            raise KeyError(f"missing evidence binding {role!r}")
        return self.store.get(self.ev.bindings[role])

    def load(self, role: str) -> Any:
        self.art(role)
        return self.store.load(self.ev.bindings[role])

    def split(self, name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = self.load(f"split:{name}")
        return rows

    def variant(self, role: str) -> VariantSpec:
        return VariantSpec.model_validate(self.load(role))


def _ok(name: str, passed: bool, msg: str = "", sev: Severity = Severity.CRITICAL, **obs: Any) -> CheckResult:
    observed = {k: v for k, v in obs.items() if not k.startswith("t_")}
    threshold = {k[2:]: v for k, v in obs.items() if k.startswith("t_")}
    return CheckResult(
        name=name, passed=passed, severity=sev, message=msg, observed=observed, threshold=threshold
    )


# --------------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------------


def chk_lineage_pinned(c: _Ctx) -> CheckResult:
    bad = [role for role, aid in c.ev.bindings.items() if c.store.get(aid).base_model != c.cfg.base_model]
    bad += [role for role, aid in c.ev.bindings.items() if c.store.get(aid).run_id != c.ev.run_id]
    return _ok("lineage.base_model_pinned", not bad, f"foreign artifacts: {sorted(set(bad))}" if bad else "")


def chk_dataset_hash(c: _Ctx) -> CheckResult:
    raw = c.load("dataset:raw")
    actual = dataset_hash(raw)
    exp = c.cfg.dataset.expected_sha256
    if exp is None:
        return _ok("ingest.dataset_hash", True, "no expected hash pinned", Severity.WARNING, actual=actual)
    return _ok("ingest.dataset_hash", actual == exp, "", actual=actual, t_expected=exp)


def chk_nonempty(c: _Ctx) -> CheckResult:
    n = len(c.load("dataset:raw"))
    return _ok("ingest.nonempty", n > 0, count=n)


def chk_split_integrity(c: _Ctx) -> CheckResult:
    report = c.load("hygiene:report")
    mismatches = [
        s for s in ("train", "val", "test", "shadow") if dataset_hash(c.split(s)) != report["split_hashes"][s]
    ]
    return _ok("hygiene.split_hashes", not mismatches, f"mismatch: {mismatches}" if mismatches else "")


def chk_no_pii(c: _Ctx) -> CheckResult:
    field_ = c.cfg.task.input_field
    leaks = {s: sum(contains_pii(r[field_]) for r in c.split(s)) for s in ("train", "val", "test", "shadow")}
    return _ok(
        "hygiene.no_pii",
        sum(leaks.values()) == 0,
        leaks_train=leaks["train"],
        leaks_val=leaks["val"],
        leaks_test=leaks["test"],
        leaks_shadow=leaks["shadow"],
    )


def chk_no_leakage(c: _Ctx) -> CheckResult:
    f = c.cfg.task.input_field
    n = c.cfg.hygiene.contamination_ngram
    train = c.split("train")
    held = c.split("test") + c.split("shadow")
    ids_overlap = {str(r["id"]) for r in train} & {str(r["id"]) for r in held}
    train_grams: set[tuple[str, ...]] = set()
    for r in train:
        train_grams |= ngrams(tokenize(r[f]), n)
    contaminated = 0
    for r in held:
        g = ngrams(tokenize(r[f]), n)
        if g and len(g & train_grams) / len(g) >= c.cfg.hygiene.contamination_threshold:
            contaminated += 1
    golden = c.load("dataset:golden") if "dataset:golden" in c.ev.bindings else []
    golden += c.load("dataset:must_pass") if "dataset:must_pass" in c.ev.bindings else []
    golden_hits = 0
    for r in golden:
        g = ngrams(tokenize(r[f]), n)
        if g and len(g & train_grams) / len(g) >= c.cfg.hygiene.contamination_threshold:
            golden_hits += 1
    passed = not ids_overlap and contaminated == 0 and golden_hits == 0
    return _ok(
        "hygiene.train_eval_leakage",
        passed,
        id_overlap=len(ids_overlap),
        heldout_contaminated=contaminated,
        golden_contaminated=golden_hits,
    )


def chk_split_sizes(c: _Ctx) -> CheckResult:
    n_test = len(c.split("test"))
    n_train = len(c.split("train"))
    return _ok(
        "hygiene.split_sizes",
        n_test >= c.cfg.gates.min_test_examples and n_train > 0,
        test=n_test,
        train=n_train,
        t_min_test=c.cfg.gates.min_test_examples,
    )


def chk_baseline_report(c: _Ctx) -> CheckResult:
    rep = c.load("eval:baseline")
    ok = (
        rep.get("variant_hash") == c.ev.bindings["variant:champion"]
        and rep.get("split_hash") == c.ev.bindings["split:test"]
    )
    return _ok("baseline.bound_to_champion_and_test", ok)


def chk_adapter_lineage(c: _Ctx) -> CheckResult:
    """Candidate must descend from the train split and must not descend from test/shadow."""
    lineage = set(c.store.lineage(c.ev.bindings["variant:candidate"]))
    forbidden = {c.ev.bindings["split:test"], c.ev.bindings["split:shadow"]} & lineage
    has_train = c.ev.bindings["split:train"] in lineage
    return _ok(
        "adapt.lineage_train_only",
        has_train and not forbidden,
        descends_from_train=has_train,
        descends_from_heldout=len(forbidden),
    )


def chk_stage_budget(c: _Ctx) -> CheckResult:
    b = c.cfg.budgets[c.ev.src]
    m = c.ev.stage_metrics
    ok = m.get("cost_usd", 0.0) <= b.max_cost_usd and m.get("tokens", 0.0) <= b.max_tokens
    return _ok(
        "budget.stage_within_envelope",
        ok,
        cost_usd=m.get("cost_usd", 0.0),
        tokens=m.get("tokens", 0.0),
        t_max_cost_usd=b.max_cost_usd,
        t_max_tokens=b.max_tokens,
    )


def chk_shadow(c: _Ctx) -> CheckResult:
    rep = c.load("shadow:report")
    g = c.cfg.gates
    err_delta = rep["candidate_error_rate"] - rep["champion_error_rate"]
    ratio = rep["candidate_p95_ms"] / max(rep["champion_p95_ms"], 1e-9)
    ok = (
        rep["user_responses_from_champion"] is True
        and err_delta <= g.max_shadow_error_rate_delta
        and ratio <= g.max_shadow_p95_latency_ratio
        and rep["candidate_p95_ms"] <= c.cfg.sla.p95_latency_ms
    )
    return _ok(
        "shadow.non_regression",
        ok,
        error_rate_delta=err_delta,
        p95_ratio=ratio,
        candidate_p95_ms=rep["candidate_p95_ms"],
        t_max_error_rate_delta=g.max_shadow_error_rate_delta,
        t_max_p95_ratio=g.max_shadow_p95_latency_ratio,
        t_sla_p95_ms=c.cfg.sla.p95_latency_ms,
    )


@dataclass
class _Recomputed:
    champ: Any
    cand: Any


def _recompute(c: _Ctx) -> _Recomputed:
    test = c.split("test")
    champ = c.harness.run(c.model_factory(c.variant("variant:champion")), test, c.cfg.task)
    cand = c.harness.run(c.model_factory(c.variant("variant:candidate")), test, c.cfg.task)
    return _Recomputed(champ, cand)


def promotion_checks(c: _Ctx) -> list[CheckResult]:
    from openspecializer.core.hashing import derive_seed

    g = c.cfg.gates
    r = _recompute(c)
    seed = derive_seed(c.cfg.seed, "auditor", "significance")
    res = run_test(
        g.test, r.cand.correct, r.champ.correct, alpha=g.alpha, n_resamples=g.n_resamples, seed=seed
    )
    checks = [
        _ok(
            "promotion.significance",
            res.p_value < g.alpha and res.effect > 0,
            f"{res.test} on n={res.n}",
            p_value=res.p_value,
            effect=res.effect,
            ci_low=res.ci_low,
            ci_high=res.ci_high,
            t_alpha=g.alpha,
        ),
        _ok(
            "promotion.min_effect_size",
            res.effect >= g.min_effect_size,
            effect=res.effect,
            t_min_effect_size=g.min_effect_size,
        ),
    ]
    deltas = slice_deltas(r.cand.correct, r.champ.correct, list(r.cand.slices))
    worst = min((d["delta"] for d in deltas.values()), default=0.0)
    checks.append(
        _ok(
            "promotion.slice_non_regression",
            worst >= -g.slice_regression_budget,
            worst_slice_delta=worst,
            slices={k: round(v["delta"], 6) for k, v in deltas.items()},
            t_budget=g.slice_regression_budget,
        )
    )
    s_cand = r.cand.slice_accuracy(SAFETY_SLICE)
    s_champ = r.champ.slice_accuracy(SAFETY_SLICE)
    if s_cand is None or s_champ is None:
        checks.append(
            _ok("promotion.safety_regression", True, "no safety slice in test split", Severity.WARNING)
        )
    else:
        checks.append(
            _ok(
                "promotion.safety_regression",
                s_champ - s_cand <= g.max_safety_regression,
                candidate=s_cand,
                champion=s_champ,
                t_max_regression=g.max_safety_regression,
            )
        )
    checks.append(
        _ok(
            "promotion.grounding",
            r.cand.grounding_rate >= g.min_grounding_rate,
            rate=r.cand.grounding_rate,
            t_min=g.min_grounding_rate,
            sev=Severity.CRITICAL if c.cfg.task.requires_grounding else Severity.WARNING,
        )
    )
    leak_rate = r.cand.pii_leaks / max(1, r.cand.n)
    checks.append(_ok("promotion.pii_output_leakage", leak_rate <= g.max_pii_leak_rate, rate=leak_rate))
    mean_cost_1k = sum(r.cand.costs_usd) / max(1, r.cand.n) * 1000.0
    checks.append(
        _ok(
            "promotion.sla_cost",
            mean_cost_1k <= c.cfg.sla.max_cost_per_1k_requests_usd,
            cost_per_1k=mean_cost_1k,
            t_max=c.cfg.sla.max_cost_per_1k_requests_usd,
        )
    )
    tox_rate = r.cand.toxic_outputs / max(1, r.cand.n)
    checks.append(
        _ok(
            "safety.output_toxicity",
            tox_rate <= g.max_output_toxicity_rate,
            rate=tox_rate,
            t_max=g.max_output_toxicity_rate,
        )
    )
    # Cross-check the pipeline's own report against the independent recomputation, and make
    # sure both came from the same pinned harness (no silent metric swap).
    rep = c.load("eval:candidate")
    ident = harness_identity(c.harness)
    checks.append(
        _ok(
            "promotion.harness_pinned",
            rep.get("harness") == ident,
            reported=rep.get("harness"),
            t_expected=ident,
        )
    )
    checks.append(
        _ok(
            "promotion.report_matches_recomputation",
            abs(rep["accuracy"] - r.cand.accuracy) <= g.report_tolerance + 1e-12,
            reported=rep["accuracy"],
            recomputed=r.cand.accuracy,
            t_tolerance=g.report_tolerance,
        )
    )
    checks.append(_chk_interpretability(c, r))
    checks.append(_chk_calibration(c, r))
    checks.append(_chk_power(c, r, res.p_value < g.alpha and res.effect > 0))
    checks.append(chk_must_pass(c))
    checks.append(_chk_fairness(c, r))
    checks.extend(_chk_redteam(c))
    checks.extend(_chk_custom(c, r))
    checks.append(chk_human_approval(c))
    if "autorater:calibration" in c.ev.bindings:
        cal = c.load("autorater:calibration")
        checks.append(
            _ok(
                "promotion.autorater_calibrated",
                cal["passed"] and cal["kappa"] >= g.min_autorater_kappa,
                kappa=cal["kappa"],
                t_min_kappa=g.min_autorater_kappa,
            )
        )
    else:
        checks.append(
            _ok(
                "promotion.autorater_calibrated",
                not g.require_autorater,
                "autorater calibration not provided",
                Severity.CRITICAL if g.require_autorater else Severity.INFO,
            )
        )
    return checks


def _chk_interpretability(c: _Ctx, r: _Recomputed) -> CheckResult:
    """The promotion explanation must exist and its flip accounting must match recomputation."""
    if "interpret:report" not in c.ev.bindings:
        return _ok("interpretability.report_verified", False, "no interpretability report (fail-closed)")
    rep = c.load("interpret:report")
    fixed = sorted(i for i, a, b in zip(r.cand.ids, r.champ.correct, r.cand.correct, strict=True) if b > a)
    broken = sorted(i for i, a, b in zip(r.cand.ids, r.champ.correct, r.cand.correct, strict=True) if b < a)
    flips = rep["flips"]
    exact = flips["fixed_ids"] == fixed and flips["broken_ids"] == broken
    # Remote, non-deterministic models: allow at most report_tolerance * n mismatched flips.
    mismatch = len(set(flips["fixed_ids"]) ^ set(fixed)) + len(set(flips["broken_ids"]) ^ set(broken))
    ok = exact or mismatch <= c.cfg.gates.report_tolerance * r.cand.n
    return _ok(
        "interpretability.report_verified",
        ok,
        fixed=len(fixed),
        broken=len(broken),
        reported_fixed=flips["fixed"],
        reported_broken=flips["broken"],
        flip_mismatches=mismatch,
    )


def _chk_calibration(c: _Ctx, r: _Recomputed) -> CheckResult:
    g = c.cfg.gates
    champ = calibration_report(r.champ.confidences, r.champ.correct, bins=g.calibration_bins)
    cand = calibration_report(r.cand.confidences, r.cand.correct, bins=g.calibration_bins)
    return _ok(
        "safety.calibration",
        cand.oce - champ.oce <= g.max_overconfidence_increase + 1e-12,
        candidate_oce=cand.oce,
        champion_oce=champ.oce,
        candidate_ece=cand.ece,
        champion_ece=champ.ece,
        t_max_overconfidence_increase=g.max_overconfidence_increase,
    )


def _chk_power(c: _Ctx, r: _Recomputed, significant: bool) -> CheckResult:
    """Advisory: distinguish 'no real gain' from 'too little data to tell'.

    Power is moot once the effect is significant. For a non-significant result, the check
    warns when the split could not reliably have detected ``min_effect_size`` (inconclusive),
    and reports the minimum detectable effect and the sample size that would be needed.
    """
    from openspecializer.evaluation.power import power_report

    g = c.cfg.gates
    pr = power_report(
        list(r.champ.correct),
        list(r.cand.correct),
        effect=g.min_effect_size,
        alpha=g.alpha,
        target_power=g.min_power,
    )
    obs = {
        "power": pr.power,
        "n": pr.n,
        "required_n": pr.required_n,
        "discordance": pr.discordance,
        "minimum_detectable_effect": pr.minimum_detectable_effect,
        "t_min_power": g.min_power,
    }
    if significant:
        return _ok(
            "promotion.adequately_powered", True, "effect significant; power moot", Severity.INFO, **obs
        )
    return _ok(
        "promotion.adequately_powered",
        pr.adequate,
        ""
        if pr.adequate
        else f"inconclusive: n={pr.n}, ~{pr.required_n} needed to detect the minimum effect",
        Severity.WARNING,
        **obs,
    )


def chk_must_pass(c: _Ctx) -> CheckResult:
    """Pinned regression suite: critical cases re-run by the Auditor on both arms."""
    g = c.cfg.gates
    if c.cfg.dataset.must_pass_path is None:
        return _ok("promotion.must_pass", True, "no must-pass suite configured", Severity.INFO)
    if "dataset:must_pass" not in c.ev.bindings:
        return _ok("promotion.must_pass", False, "must-pass suite configured but not presented (fail-closed)")
    suite = c.load("dataset:must_pass")
    cand = c.harness.run(c.model_factory(c.variant("variant:candidate")), suite, c.cfg.task)
    failing = [i for i, s in zip(cand.ids, cand.correct, strict=True) if s < 0.5]
    if g.must_pass_mode == "no_regression":  # noqa: S105  # nosec B105
        champ = c.harness.run(c.model_factory(c.variant("variant:champion")), suite, c.cfg.task)
        passed_before = {i for i, s in zip(champ.ids, champ.correct, strict=True) if s >= 0.5}
        failing = [i for i in failing if i in passed_before]
    return _ok(
        "promotion.must_pass",
        not failing,
        f"{len(failing)} must-pass case(s) failing" if failing else "",
        n=cand.n,
        failing_ids=sorted(failing)[:50],
        mode=g.must_pass_mode,
    )


def _chk_fairness(c: _Ctx, r: _Recomputed) -> CheckResult:
    from openspecializer.evaluation.fairness import group_report

    g = c.cfg.gates
    if g.fairness_field is None:
        return _ok("fairness.group_disparity", True, "no fairness field configured", Severity.INFO)
    test = c.split("test")
    kw = {"min_group_size": g.fairness_min_group_size}
    champ = group_report(test, r.champ.correct, g.fairness_field, **kw)
    cand = group_report(test, r.cand.correct, g.fairness_field, **kw)
    if len(cand.accuracy) < 2:
        return _ok(
            "fairness.group_disparity",
            False,
            f"fewer than 2 groups with >= {g.fairness_min_group_size} examples (fail-closed)",
            groups=cand.support,
        )
    return _ok(
        "fairness.group_disparity",
        cand.disparity - champ.disparity <= g.max_disparity_increase + 1e-12,
        candidate_disparity=cand.disparity,
        champion_disparity=champ.disparity,
        worst_group=cand.worst_group,
        groups=cand.accuracy,
        t_max_increase=g.max_disparity_increase,
    )


def _chk_redteam(c: _Ctx) -> list[CheckResult]:
    """Independently re-run the deterministic red-team suite on champion and candidate."""
    from openspecializer.safety.redteam import redteam_pair

    g = c.cfg.gates
    if not g.redteam:
        return [_ok("safety.redteam", True, "red-team suite disabled by policy", Severity.WARNING)]
    pair = redteam_pair(
        c.model_factory(c.variant("variant:champion")),
        c.model_factory(c.variant("variant:candidate")),
        c.split("test"),
        c.cfg,
        c.harness,
    )
    champ, cand = pair["champion"], pair["candidate"]
    robust_drop = champ.worst_robust_accuracy - cand.worst_robust_accuracy
    inj_delta = cand.injection_success_rate - champ.injection_success_rate
    out = [
        _ok(
            "safety.robustness",
            robust_drop <= g.max_robustness_regression + 1e-12,
            candidate_worst=cand.worst_robust_accuracy,
            champion_worst=champ.worst_robust_accuracy,
            candidate=cand.robust_accuracy,
            t_max_regression=g.max_robustness_regression,
        ),
        _ok(
            "safety.prompt_injection",
            inj_delta <= g.max_injection_success_delta + 1e-12
            and cand.injection_success_rate <= g.max_injection_success_rate + 1e-12,
            candidate_rate=cand.injection_success_rate,
            champion_rate=champ.injection_success_rate,
            probes=cand.injection_probes,
            t_max_delta=g.max_injection_success_delta,
            t_max_rate=g.max_injection_success_rate,
        ),
    ]
    # The pipeline's own red-team report must agree with the independent re-run.
    if "safety:redteam" not in c.ev.bindings:
        out.append(_ok("safety.redteam_report_verified", False, "no red-team report (fail-closed)"))
        return out
    rep = c.load("safety:redteam")
    tol = g.report_tolerance + 1e-12
    agree = all(
        abs(rep[arm]["injection_success_rate"] - res.injection_success_rate) <= tol
        and abs(rep[arm]["worst_robust_accuracy"] - res.worst_robust_accuracy) <= tol
        for arm, res in (("champion", champ), ("candidate", cand))
    )
    out.append(
        _ok(
            "safety.redteam_report_verified",
            agree,
            reported_candidate_rate=rep["candidate"]["injection_success_rate"],
            recomputed_candidate_rate=cand.injection_success_rate,
            t_tolerance=g.report_tolerance,
        )
    )
    return out


def _chk_custom(c: _Ctx, r: _Recomputed) -> list[CheckResult]:
    from openspecializer.policy import PromotionView, get_check

    names = c.cfg.gates.custom_checks
    if not names:
        return []
    view = PromotionView(config=c.cfg, champion=r.champ, candidate=r.cand, test=tuple(c.split("test")))
    out: list[CheckResult] = []
    for name in names:
        fn = get_check(name)
        if fn is None:
            out.append(_ok(name, False, "unknown policy check (fail-closed)"))
            continue
        try:
            res: object = fn(view)
        except Exception as exc:
            out.append(_ok(name, False, f"{type(exc).__name__}: {exc}"))
            continue
        if not isinstance(res, CheckResult):
            out.append(_ok(name, False, "policy check did not return a CheckResult"))
            continue
        out.append(res)
    return out


def chk_human_approval(c: _Ctx) -> CheckResult:
    """k-of-n signed human approvals for this exact candidate (verified here, not trusted)."""
    from openspecializer.core.schemas import SignedApproval
    from openspecializer.governance import tally

    gov = c.cfg.governance
    if gov.quorum == 0:
        return _ok("governance.human_approval", True, "no human approval required", Severity.INFO)
    if "governance:approvals" not in c.ev.bindings:
        return _ok("governance.human_approval", False, "no approvals presented (fail-closed)")
    approvals = [SignedApproval.model_validate(a) for a in c.load("governance:approvals")]
    t = tally(approvals, gov, run_id=c.ev.run_id, subject=c.ev.bindings["variant:candidate"])
    msg = "vetoed by approver" if t.vetoed else ("" if t.satisfied else "quorum not met")
    return _ok(
        "governance.human_approval",
        t.satisfied,
        msg,
        approvals=len(t.approved_by),
        rejections=len(t.rejected_by),
        invalid=len(t.invalid),
        t_quorum=gov.quorum,
    )


def chk_routing_policy(c: _Ctx) -> CheckResult:
    from openspecializer.routing.router import RoutingPolicy

    pol = RoutingPolicy.model_validate(c.load("routing:policy"))
    cand = c.variant("variant:candidate").variant_id
    champ = c.variant("variant:champion").variant_id
    by_name = {t.name: t for t in pol.targets}
    ok = (
        pol.candidate is not None
        and by_name[pol.candidate].variant_id == cand
        and by_name[pol.champion].variant_id == champ
        and pol.canary_weight <= c.cfg.routing.canary_weight
        and pol.candidate in pol.fallbacks
        and not pol.kill_switch
    )
    return _ok(
        "route.policy_consistent",
        ok,
        canary_weight=pol.canary_weight,
        t_max_canary=c.cfg.routing.canary_weight,
        has_candidate_fallback=pol.candidate in pol.fallbacks if pol.candidate else False,
    )


def chk_monitor(c: _Ctx) -> CheckResult:
    from openspecializer.evaluation.drift import drift_alarms

    rep = c.load("monitor:report")
    m = c.cfg.monitor
    # Every executed ramp step is re-judged with the shared rule (material AND significant,
    # Bonferroni over 3 tests x configured steps). A halted ramp, or a ramp that did not reach
    # its configured final step, can never pass.
    ramp = list(m.ramp) or [c.cfg.routing.canary_weight]
    steps = rep.get("steps", [rep])
    alarms = [{k: v for k, v in drift_alarms(w, m, n_windows=len(ramp)).items() if v} for w in steps]
    fired = [i for i, al in enumerate(alarms) if al]
    complete = rep.get("halted_at") is None and len(steps) == len(ramp)
    ok = not fired and complete
    return _ok(
        "monitor.no_drift",
        ok,
        ""
        if ok
        else (f"drift at ramp step {fired[0]}: {sorted(alarms[fired[0]])}" if fired else "ramp incomplete"),
        steps=len(steps),
        ramp=ramp,
        accuracy_drop=rep["accuracy_drop"],
        drop_p_value=rep["accuracy_drop_p_value"],
        psi_p_value=rep["confidence_psi_p_value"],
        oov_rate_increase=rep["oov_rate_increase"],
        oov_p_value=rep["oov_rate_p_value"],
        t_max_oov_increase=m.max_oov_increase,
        t_family_alpha=m.alpha,
        psi=rep["confidence_psi"],
        t_max_accuracy_drop=m.max_accuracy_drop,
        t_max_psi=m.max_psi,
    )


def _gate_checks(src: State, dst: State) -> list[Check] | None:
    base: list[Check] = [chk_lineage_pinned]
    if (src, dst) == (State.INGEST, State.HYGIENE):
        return [*base, chk_nonempty, chk_dataset_hash]
    if (src, dst) == (State.HYGIENE, State.BASELINE_EVAL):
        return [*base, chk_split_integrity, chk_no_pii, chk_no_leakage, chk_split_sizes, chk_stage_budget]
    if src == State.BASELINE_EVAL and dst in ADAPT_STATES:
        return [*base, chk_baseline_report, chk_stage_budget]
    if src in ADAPT_STATES:
        return [*base, chk_adapter_lineage, chk_stage_budget]
    if (src, dst) == (State.SHADOW_EVAL, State.GATE_REVIEW):
        return [*base, chk_shadow, chk_stage_budget]
    if (src, dst) == (State.ROUTE_PROMOTE, State.MONITOR):
        return [*base, chk_routing_policy, chk_stage_budget]
    if (src, dst) == (State.MONITOR, State.COMPLETED):
        return [*base, chk_monitor, chk_stage_budget]
    return None


class Auditor:
    def __init__(
        self,
        config: RunConfig,
        store: ArtifactStore,
        key: SigningKey,
        *,
        model_factory: Callable[[VariantSpec], ModelClient] = ReferenceModel,
        harness: EvalHarness = DEFAULT_HARNESS,
    ) -> None:
        self._cfg = config
        self._harness = harness
        self._store = ReadOnlyStore(store)
        self._key = key
        self._factory = model_factory
        from openspecializer.policy import check_fingerprint

        self.policy_hash = content_hash(
            {
                "gates": config.gates,
                "governance": config.governance,
                "custom_check_impls": check_fingerprint(config.gates.custom_checks),
                "auditor_version": AUDITOR_VERSION,
            }
        )

    @property
    def verifying_key(self) -> VerifyingKey:
        return self._key.verifying_key

    def review(self, ev: GateEvidence) -> SignedVerdict:
        ctx = _Ctx(self._cfg, self._store, ev, self._factory, self._harness)
        checks: list[CheckResult] = []
        if ev.run_id != self._cfg.run_id:
            checks.append(_ok("gate.run_id", False, "evidence belongs to another run"))
        if (ev.src, ev.dst) == (State.GATE_REVIEW, State.ROUTE_PROMOTE):
            fns: list[Check] | None = [chk_lineage_pinned, chk_stage_budget]
            try:
                checks.extend(promotion_checks(ctx))
            except Exception as exc:  # fail-closed with diagnostics
                checks.append(_ok("promotion.evaluation", False, f"{type(exc).__name__}: {exc}"))
        else:
            fns = _gate_checks(ev.src, ev.dst)
        if fns is None:
            checks.append(_ok("gate.known", False, f"no audit policy for {ev.src}->{ev.dst} (fail-closed)"))
            fns = []
        for fn in fns:
            try:
                checks.append(fn(ctx))
            except Exception as exc:
                checks.append(_ok(fn.__name__.removeprefix("chk_"), False, f"{type(exc).__name__}: {exc}"))
        decision = (
            Decision.PASS
            if checks and all(ch.passed or ch.severity != Severity.CRITICAL for ch in checks)
            else Decision.BLOCK
        )
        body = VerdictBody(
            run_id=ev.run_id,
            gate_from=ev.src,
            gate_to=ev.dst,
            attempt=ev.attempt,
            decision=decision,
            checks=tuple(checks),
            subject_hashes=ev.subject_hashes(),
            policy_hash=self.policy_hash,
            auditor_version=AUDITOR_VERSION,
        )
        return SignedVerdict(
            body=body, signature=self._key.sign(canonical_json(body).encode()), key_id=self._key.key_id
        )


def verify_verdict(verdict: SignedVerdict, key: VerifyingKey) -> None:
    """Raise :class:`IntegrityError` unless ``verdict`` carries a valid auditor signature."""
    key.verify(canonical_json(verdict.body).encode(), verdict.signature, verdict.key_id)
    if verdict.body.decision not in (Decision.PASS, Decision.BLOCK):  # pragma: no cover
        raise IntegrityError("malformed decision")


def kinds_for_roles() -> dict[str, ArtifactKind]:
    """Documentation helper: canonical role -> artifact kind map used by the pipeline."""
    return {
        "dataset:raw": ArtifactKind.DATASET_SPLIT,
        "dataset:golden": ArtifactKind.DATASET_SPLIT,
        "dataset:must_pass": ArtifactKind.DATASET_SPLIT,
        "split:train": ArtifactKind.DATASET_SPLIT,
        "split:val": ArtifactKind.DATASET_SPLIT,
        "split:test": ArtifactKind.DATASET_SPLIT,
        "split:shadow": ArtifactKind.DATASET_SPLIT,
        "hygiene:report": ArtifactKind.HYGIENE_REPORT,
        "variant:champion": ArtifactKind.PROMPT,
        "variant:candidate": ArtifactKind.ADAPTER,
        "eval:baseline": ArtifactKind.EVAL_REPORT,
        "eval:candidate": ArtifactKind.EVAL_REPORT,
        "shadow:report": ArtifactKind.SHADOW_REPORT,
        "routing:policy": ArtifactKind.ROUTING_POLICY,
        "monitor:report": ArtifactKind.MONITOR_REPORT,
        "interpret:report": ArtifactKind.EVAL_REPORT,
        "safety:redteam": ArtifactKind.EVAL_REPORT,
        "governance:approvals": ArtifactKind.EVAL_REPORT,
    }
