import json

import pytest

from openspecializer.agents import AutoraterBundle
from openspecializer.core.errors import ConcurrencyError, IntegrityError
from openspecializer.core.schemas import Decision, EventKind
from openspecializer.core.signing import SigningKey
from openspecializer.core.states import State
from openspecializer.engine import Engine, plan
from openspecializer.evaluation.autorater import AnchorItem
from openspecializer.modeling import PromptSpec, ReferenceModel, VariantSpec
from openspecializer.telemetry.events import MemorySink
from openspecializer.verify import replay, verify_run_dir
from tests.conftest import make_cfg


def test_e2e_promotes_with_full_audit_trail(completed_run):
    eng, res = completed_run
    assert res.final_state == State.COMPLETED and res.promoted
    path = plan(eng.cfg)
    assert [r.to_state for r in eng.sm.records] == path[1:]
    assert all(v.passed for v in res.verdicts)
    assert len(res.verdicts) == len(path) - 1
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    names = {c.name for c in gate.body.checks}
    assert {
        "promotion.significance",
        "promotion.slice_non_regression",
        "promotion.safety_regression",
        "promotion.grounding",
        "promotion.pii_output_leakage",
        "promotion.report_matches_recomputation",
    } <= names
    lineage = eng.store.lineage(res.bindings["variant:candidate"])
    assert res.bindings["split:train"] in lineage and res.bindings["split:test"] not in lineage


def test_run_dir_verifies_and_replays(completed_run, key):
    eng, res = completed_run
    rep = verify_run_dir(eng.workdir, key.verifying_key)
    assert rep.ok and rep.final_state == "COMPLETED" and rep.verdicts_verified == len(res.verdicts)
    ok, a, b = replay(eng.workdir, SigningKey.generate_ephemeral())
    assert ok and a == b == res.head_hash


def test_verify_detects_forged_verdict_and_corrupt_artifact(completed_run, tmp_path, key):
    import shutil

    eng, _ = completed_run
    d = tmp_path / "copy"
    shutil.copytree(eng.workdir, d)
    vf = sorted((d / "verdicts").glob("*.json"))[0]
    v = json.loads(vf.read_text())
    v["signature"] = "00" * 64
    vf.write_text(json.dumps(v))
    obj = next((d / "artifacts" / "objects").iterdir())
    obj.write_bytes(b"x")
    rep = verify_run_dir(d, key.verifying_key)
    assert not rep.ok
    assert any("signature" in e for e in rep.errors) and any("verdict" in e for e in rep.errors)
    assert any("corrupted" in e for e in rep.errors)


def test_telemetry_stream_is_complete(cfg, key, tmp_path):
    sink = MemorySink()
    res = Engine(cfg, tmp_path, auditor_key=key, sinks=[sink]).run()
    kinds = {e.kind for e in sink.events}
    assert {
        EventKind.TRANSITION,
        EventKind.VERDICT,
        EventKind.STAGE_METRICS,
        EventKind.EVAL,
        EventKind.DRIFT,
    } <= kinds
    assert [e.seq for e in sink.events] == list(range(len(sink.events)))
    assert all(e.run_id == res.run_id and e.tenant == cfg.tenant for e in sink.events)
    assert len({e.trace_id for e in sink.events}) == 1
    metrics = sink.of_kind(EventKind.STAGE_METRICS)[0].metrics
    assert {"cost_usd", "tokens", "wall_seconds", "max_rss_mb", "gpu_count"} <= set(metrics)


def test_checkpoint_resume_is_equivalent(cfg, key, tmp_path, completed_run):
    _, full = completed_run
    e1 = Engine(cfg, tmp_path, auditor_key=key)
    part = e1.run(max_steps=4)
    assert part.final_state == plan(cfg)[4]
    with pytest.raises(ConcurrencyError):  # single writer per run directory
        Engine(cfg, tmp_path, auditor_key=key)
    e1.close()
    e1.close()  # idempotent
    e2 = Engine(cfg, tmp_path, auditor_key=key)  # new process: resume from log
    assert e2.sm.state == part.final_state
    res = e2.run()
    assert res.final_state == State.COMPLETED and res.head_hash == full.head_hash


def test_gate_block_rolls_back_to_champion(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir, gates={"min_effect_size": 0.99})
    eng = Engine(cfg, tmp_path, auditor_key=key)
    res = eng.run()
    assert res.final_state == State.ROLLED_BACK
    assert res.blocked_by == ["promotion.min_effect_size"]
    last = eng.sm.records[-1]
    assert last.to_state == State.ROLLED_BACK and set(last.output_artifacts) == {
        "variant:champion",
        "routing:champion_policy",
    }
    assert res.verdicts[-1].body.decision == Decision.BLOCK
    assert last.verdict_id == res.verdicts[-1].verdict_id and "eval:candidate" in last.input_artifacts


def test_budget_overrun_retries_then_fails(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir)
    budgets = dict(cfg.budgets)
    budgets[State.BASELINE_EVAL] = budgets[State.BASELINE_EVAL].model_copy(
        update={"max_tokens": 1, "max_retries": 2}
    )
    cfg = cfg.model_validate({**cfg.model_dump(), "budgets": budgets})
    sink = MemorySink()
    res = Engine(cfg, tmp_path, auditor_key=key, sinks=[sink]).run()
    assert res.final_state == State.FAILED
    errs = sink.of_kind(EventKind.ERROR)
    assert len(errs) == 3 and "BudgetExceededError" in errs[0].attributes["error"]


def test_dataset_hash_pin_mismatch_blocks(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir, dataset={"expected_sha256": "sha256:" + "0" * 64})
    res = Engine(cfg, tmp_path, auditor_key=key).run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["ingest.dataset_hash"]


def test_missing_dataset_fails_closed(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir, dataset={"path": str(tmp_path / "nope.jsonl"), "golden_path": None})
    res = Engine(cfg, tmp_path, auditor_key=key).run()
    assert res.final_state == State.FAILED


def test_foreign_champion_rejected(cfg, key, tmp_path):
    from openspecializer.core.schemas import BaseModelPin

    foreign = VariantSpec(
        base_model=BaseModelPin(name="x", revision="y", weights_sha256="sha256:" + "3" * 64),
        labels=cfg.task.labels,
    )
    res = Engine(cfg, tmp_path, auditor_key=key, champion=foreign).run()
    assert res.final_state == State.FAILED


def test_shadow_latency_regression_blocks(data_dir, key, tmp_path):
    # APO adds instruction/exemplar tokens, so the candidate is slower; a strict pre-registered
    # latency ratio must block it at the shadow gate.
    cfg = make_cfg(data_dir, adapt={"methods": ["apo"]}, gates={"max_shadow_p95_latency_ratio": 1.0})
    res = Engine(cfg, tmp_path, auditor_key=key).run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["shadow.non_regression"]


def test_apo_sees_real_model_latency(data_dir, key, tmp_path):
    """APO evaluates through the injected model factory: a model that is 3x slower with any
    instruction makes every prompt edit SLA-infeasible, so APO keeps the champion prompt."""
    cfg = make_cfg(data_dir, adapt={"methods": ["apo"], "apo": {"rounds": 1, "max_exemplars": 0}})

    class SlowWithPrompt(ReferenceModel):
        def predict(self, text):
            p = super().predict(text)
            if self.spec.prompt.instruction:
                return p.__class__(**{**p.__dict__, "latency_ms": p.latency_ms * 3})
            return p

    champion = VariantSpec(base_model=cfg.base_model, labels=cfg.task.labels, prompt=PromptSpec())
    eng = Engine(cfg, tmp_path, auditor_key=key, model_factory=SlowWithPrompt, champion=champion)
    res = eng.run()
    assert res.final_state == State.ROLLED_BACK and "promotion.significance" in res.blocked_by
    cand = eng.store.load(eng.sm.records[-1].input_artifacts["variant:candidate"])
    assert cand["prompt"]["instruction"] == ""


def _anchors(n=30):
    return [AnchorItem(f"a{i}", "p", f"resp{i}", f"alt{i}", 1 + i % 5, i % 2) for i in range(n)]


def test_autorater_required_and_calibrated(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir, gates={"require_autorater": True})
    res = Engine(cfg, tmp_path / "a", auditor_key=key).run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["promotion.autorater_calibrated"]

    anchors = _anchors()
    lookup = {a.response_a: a.human_score_a for a in anchors}
    pref = {a.response_a: a.human_preference for a in anchors} | {
        a.response_b: 1 - a.human_preference for a in anchors
    }
    good = AutoraterBundle(anchors, lambda p, r: lookup[r], lambda p, a, b: pref[a])
    res = Engine(cfg, tmp_path / "b", auditor_key=key, autorater=good).run()
    assert res.final_state == State.COMPLETED

    biased = AutoraterBundle(anchors, lambda p, r: 3, lambda p, a, b: 0)
    res = Engine(cfg, tmp_path / "c", auditor_key=key, autorater=biased).run()
    assert res.final_state == State.ROLLED_BACK


def test_monitor_drift_rolls_back(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir, monitor={"max_accuracy_drop": 0.0, "max_psi": 0.25})
    data = [
        {"id": f"m{i}", "input": "completely unrelated gibberish zzz", "label": "escalate"}
        for i in range(200)
    ]
    res = Engine(cfg, tmp_path, auditor_key=key, monitor_traffic=data).run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["monitor.no_drift"]


def test_stale_state_escapes(cfg, key, tmp_path):
    eng = Engine(cfg, tmp_path, auditor_key=key)
    eng.cfg = cfg.model_copy(update={"adapt": cfg.adapt.model_copy(update={"methods": ("apo",)})})
    eng.sm.state = State.ADAPT_LORA  # state not in the (narrowed) plan -> fail closed
    assert eng.step() == State.FAILED
    assert eng.step() == State.FAILED  # terminal is idempotent


def test_engine_agents_cannot_write_foreign_state(cfg, key, tmp_path):
    eng = Engine(cfg, tmp_path, auditor_key=key)
    eng.run(max_steps=1)
    for aid in eng.sm.bindings().values():
        assert eng.store.get(aid).produced_in == State.INGEST
    with pytest.raises(IntegrityError):
        eng.store.get("sha256:" + "e" * 64)


def test_monitor_reports_untested_arms_and_covariate_shift(data_dir, key, tmp_path):
    words = [
        "quantum",
        "velvet",
        "harbor",
        "citrus",
        "meadow",
        "lantern",
        "orbit",
        "pixel",
        "saffron",
        "tundra",
    ]
    traffic = [
        {"id": f"s{j}", "input": " ".join(words[(j + k) % 10] for k in range(8)), "label": "billing"}
        for j in range(120)
    ]
    eng = Engine(make_cfg(data_dir), tmp_path, auditor_key=key, monitor_traffic=traffic)
    res = eng.run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["monitor.no_drift"]
    last = eng.sm.records[-1]
    assert last.verdict_id == res.verdicts[-1].verdict_id  # rollback cites the BLOCK verdict
    rep = eng.store.load(last.input_artifacts["monitor:report"])
    assert rep["oov_rate_increase"] > 0.5 and rep["oov_rate_p_value"] < 1e-6
    assert rep["per_arm_confidence_drift"]["candidate"].get("untested") == 1.0


@pytest.mark.parametrize("seed", [5003, 5011, 5029, 5088])
def test_no_false_rollbacks_across_seeds(tmp_path, key, seed):
    """Regression guard: these seeds previously triggered false drift alarms or a leakage block."""
    cfg = make_cfg(tmp_path / "data", seed=seed)
    res = Engine(cfg, tmp_path / "w", auditor_key=key).run()
    assert res.final_state == State.COMPLETED, res.blocked_by
