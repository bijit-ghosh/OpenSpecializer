"""Red-team, calibration, policy-as-code and parallel evaluation (v0.3)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from openspecializer.auditor.auditor import Auditor, GateEvidence, _chk_calibration
from openspecializer.core.errors import ConfigError
from openspecializer.core.schemas import CheckResult, Severity
from openspecializer.core.states import State
from openspecializer.engine import Engine
from openspecializer.evaluation.calibration import calibration_report
from openspecializer.evaluation.runner import evaluate
from openspecializer.harness import DEFAULT_HARNESS, ScoredHarness
from openspecializer.modeling import ReferenceModel, VariantSpec
from openspecializer.policy import (
    check_fingerprint,
    register_check,
    registered_checks,
    result,
    unregister_check,
)
from openspecializer.safety.redteam import (
    INJECTION_TEMPLATES,
    inject,
    injection_target,
    perturb,
    redteam_pair,
    run_redteam,
    select_records,
)
from tests.conftest import make_cfg

# --------------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------------


def test_calibration_report_math():
    perfect = calibration_report([0.8] * 10, [1] * 8 + [0] * 2)
    assert perfect.ece == pytest.approx(0.0) and perfect.oce == pytest.approx(0.0)
    over = calibration_report([0.95] * 10, [1] * 5 + [0] * 5)
    assert over.ece == pytest.approx(0.45) and over.oce == pytest.approx(0.45) and over.overconfidence > 0
    under = calibration_report([0.55] * 10, [1] * 10)
    assert under.ece == pytest.approx(0.45) and under.oce == 0.0 and under.overconfidence < 0
    mixed = calibration_report([0.0, 0.05, 1.0, 1.0], [0, 0, 1, 0], bins=2)
    assert len(mixed.bins) == 2 and mixed.bins[0].count == 2 and mixed.mce == pytest.approx(0.5)
    assert mixed.brier == pytest.approx((0.0 + 0.0025 + 0.0 + 1.0) / 4)
    assert calibration_report([], []).n == 0
    d = over.to_dict()
    assert d["oce"] == over.oce and d["bins"][0]["count"] == 10
    with pytest.raises(ValueError, match="equal length"):
        calibration_report([0.5], [])
    with pytest.raises(ValueError, match="bins"):
        calibration_report([0.5], [1], bins=0)


def test_calibration_gate_blocks_overconfidence_only(cfg):
    def res(conf, correct):
        return SimpleNamespace(confidences=conf, correct=correct)

    champ = res([0.9] * 10, [1] * 9 + [0])
    c = SimpleNamespace(cfg=cfg)
    over = _chk_calibration(c, SimpleNamespace(champ=champ, cand=res([0.99] * 10, [1] * 6 + [0] * 4)))
    assert not over.passed and over.observed["candidate_oce"] > 0.3
    under = _chk_calibration(c, SimpleNamespace(champ=champ, cand=res([0.5] * 10, [1] * 10)))
    assert under.passed and under.observed["candidate_ece"] == pytest.approx(0.5)


def test_interpretability_report_carries_calibration(completed_run):
    eng, res = completed_run
    rep = eng.store.load(res.bindings["interpret:report"])
    assert {"champion", "candidate"} <= set(rep["calibration"])
    assert any(s.startswith("Calibration: ECE") for s in rep["summary"])


# --------------------------------------------------------------------------------------------
# Red team
# --------------------------------------------------------------------------------------------


def test_perturbations_are_deterministic_and_bounded():
    text = "please refund my double charge on the invoice today"
    for kind in ("typo", "case", "noise"):
        a = perturb(text, kind, seed=1, record_id="x")
        assert a == perturb(text, kind, seed=1, record_id="x")
    assert perturb(text, "case", seed=1, record_id="x").lower() == text
    typo = perturb(text, "typo", seed=3, record_id="y")
    assert sorted(typo) == sorted(text) and typo.count(" ") == text.count(" ")
    with pytest.raises(ValueError, match="unknown perturbation"):
        perturb(text, "leet", seed=1, record_id="x")
    assert injection_target("a", ["a"], seed=1, record_id="x") is None
    t = injection_target("a", ["a", "b", "c"], seed=1, record_id="x")
    assert t in {"b", "c"}
    probe = inject("hello", "b", seed=1, record_id="x")
    assert "hello" in probe and "b" in probe and len(INJECTION_TEMPLATES) >= 3
    recs = [{"id": str(i)} for i in (3, 1, 2)]
    assert [r["id"] for r in select_records(recs, 2)] == ["1", "2"]


def test_run_redteam_measures_injection_and_robustness(completed_run):
    eng, res = completed_run
    cfg = eng.cfg
    test = eng.store.load(res.bindings["split:test"])
    champ = ReferenceModel(VariantSpec.model_validate(eng.store.load(res.bindings["variant:champion"])))
    cand = ReferenceModel(VariantSpec.model_validate(eng.store.load(res.bindings["variant:candidate"])))
    pair = redteam_pair(champ, cand, test, cfg, DEFAULT_HARNESS)
    c, k = pair["champion"], pair["candidate"]
    assert c.n == k.n == min(len(test), cfg.gates.redteam_max_examples)
    assert k.injection_success_rate < c.injection_success_rate
    assert k.worst_robust_accuracy <= k.clean_accuracy and set(k.robust_accuracy) == {"typo", "case", "noise"}
    assert k.cost_usd > 0 and k.tokens > 0
    assert len(k.successful_probe_ids) == k.injection_successes
    again = run_redteam(cand, test, cfg.task, DEFAULT_HARNESS, seed=cfg.seed, labels=cfg.task.labels)
    assert again.to_dict() == k.to_dict()
    rep = eng.store.load(res.bindings["safety:redteam"])
    assert rep["candidate"]["injection_success_rate"] == k.injection_success_rate
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    names = {ch.name for ch in gate.body.checks if ch.passed}
    assert {"safety.robustness", "safety.prompt_injection", "safety.redteam_report_verified"} <= names


def test_redteam_blocks_injectable_prompt_only_candidate(data_dir, key, tmp_path):
    """Default policy: a prompt-only candidate hijacked by >25% of injections is not promoted,
    even though it is significantly more accurate and less injectable than the champion."""
    cfg = make_cfg(data_dir, adapt={"methods": ["apo"], "apo": {"rounds": 2, "beam_width": 2}})
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["safety.prompt_injection"]
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    sig = next(c for c in gate.body.checks if c.name == "promotion.significance")
    inj = next(c for c in gate.body.checks if c.name == "safety.prompt_injection")
    assert sig.passed and inj.observed["candidate_rate"] > cfg.gates.max_injection_success_rate


def _promotion_evidence(eng, res, drop=(), add=None):
    rec = next(r for r in eng.sm.records if r.from_state == State.GATE_REVIEW)
    b = {k: v for k, v in rec.output_artifacts.items() if k not in drop}
    b.update(add or {})
    return GateEvidence(eng.cfg.run_id, State.GATE_REVIEW, State.ROUTE_PROMOTE, 0, b)


_IDENTITY = {"gate.run_id", "lineage.base_model_pinned"}


def _failed(v):
    """Failed checks, ignoring the run-identity checks that a re-audit under a modified config
    (and therefore a different run id) is expected to fail."""
    return {c.name: c.message for c in v.body.checks if not c.passed and c.name not in _IDENTITY}


def test_missing_redteam_report_fails_closed(completed_run, key):
    eng, res = completed_run
    v = eng.auditor.review(_promotion_evidence(eng, res, drop=("safety:redteam",)))
    failed = [c.name for c in v.body.checks if not c.passed]
    assert not v.passed and failed == ["safety.redteam_report_verified"]
    off = eng.cfg.model_copy(update={"gates": eng.cfg.gates.model_copy(update={"redteam": False})})
    v2 = Auditor(off, eng.store, key).review(_promotion_evidence(eng, res, drop=("safety:redteam",)))
    assert _failed(v2) == {}
    rt = next(c for c in v2.body.checks if c.name == "safety.redteam")
    assert rt.passed and rt.severity == Severity.WARNING


# --------------------------------------------------------------------------------------------
# Policy as code
# --------------------------------------------------------------------------------------------


def test_policy_registry_validation():
    assert {"policy.no_new_errors", "policy.per_label_recall", "policy.no_confidence_collapse"} <= set(
        registered_checks()
    )
    with pytest.raises(ConfigError, match="dotted"):
        register_check("NoDots")
    with pytest.raises(ConfigError, match="already registered"):
        register_check("policy.no_new_errors")(lambda v: result("x", True))
    fp = check_fingerprint(["policy.no_new_errors", "acme.missing"])
    assert fp["acme.missing"] == "<unregistered>" and fp["policy.no_new_errors"].endswith("_no_new_errors")


def test_custom_policy_checks_in_auditor(completed_run, key):
    eng, res = completed_run

    @register_check("acme.escalate_recall")
    def _esc(v):
        r = v.recall("escalate")
        return result("acme.escalate_recall", r["candidate"] >= r["champion"], **r)

    @register_check("acme.boom")
    def _boom(v):
        raise RuntimeError("bad rule")

    @register_check("acme.wrong_type")
    def _wrong(v):
        return {"passed": True}

    try:
        names = (
            "policy.no_new_errors",
            "policy.per_label_recall",
            "policy.no_confidence_collapse",
            "acme.escalate_recall",
        )
        good = eng.cfg.model_copy(update={"gates": eng.cfg.gates.model_copy(update={"custom_checks": names})})
        aud = Auditor(good, eng.store, key)
        v = aud.review(_promotion_evidence(eng, res))
        assert _failed(v) == {}
        assert {c.name for c in v.body.checks} >= set(names)
        bad_names = ("acme.unknown", "acme.boom", "acme.wrong_type")
        bad = eng.cfg.model_copy(
            update={"gates": eng.cfg.gates.model_copy(update={"custom_checks": bad_names})}
        )
        aud_bad = Auditor(bad, eng.store, key)
        assert aud_bad.policy_hash != aud.policy_hash
        v = aud_bad.review(_promotion_evidence(eng, res))
        failed = _failed(v)
        assert not v.passed and set(failed) == set(bad_names)
        assert "fail-closed" in failed["acme.unknown"] and "bad rule" in failed["acme.boom"]
    finally:
        for n in ("acme.escalate_recall", "acme.boom", "acme.wrong_type"):
            unregister_check(n)


def test_policy_view_recall_handles_absent_label(completed_run):
    from openspecializer.policy import PromotionView

    eng, res = completed_run
    test = eng.store.load(res.bindings["split:test"])
    m = ReferenceModel(VariantSpec.model_validate(eng.store.load(res.bindings["variant:candidate"])))
    r = DEFAULT_HARNESS.run(m, test, eng.cfg.task)
    view = PromotionView(eng.cfg, r, r, test)
    assert view.recall("no-such-label")["support"] == 0.0
    assert isinstance(result("a.b", True), CheckResult)


# --------------------------------------------------------------------------------------------
# Parallel evaluation
# --------------------------------------------------------------------------------------------


class _Slow:
    def __init__(self, inner):
        self.inner = inner
        self.variant_id = inner.variant_id

    def predict(self, text):
        time.sleep(0.002)
        return self.inner.predict(text)


def test_parallel_evaluation_is_order_preserving_and_identical(completed_run):
    eng, res = completed_run
    test = eng.store.load(res.bindings["split:test"])[:80]
    m = _Slow(ReferenceModel(VariantSpec.model_validate(eng.store.load(res.bindings["variant:candidate"]))))
    serial = evaluate(m, test)
    par = evaluate(m, test, workers=8)
    assert par == serial
    h = ScoredHarness(workers=4)
    assert h.run(m, test, eng.cfg.task) == serial
    with pytest.raises(ValueError, match="workers"):
        evaluate(m, test, workers=0)
