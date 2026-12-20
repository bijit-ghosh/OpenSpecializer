import json

import pytest

from openspecializer.auditor.auditor import Auditor, GateEvidence, ReadOnlyStore
from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.errors import GateBlockedError, IntegrityError, InvalidTransitionError
from openspecializer.core.hashing import canonical_json
from openspecializer.core.schemas import CheckResult, Decision, SignedVerdict, VerdictBody
from openspecializer.core.signing import SigningKey
from openspecializer.core.state_machine import StateMachine, guard
from openspecializer.core.states import (
    AUDITED_TRANSITIONS,
    TERMINAL_STATES,
    TRANSITIONS,
    State,
    allowed_next,
    is_legal,
)


def _verdict(key, src, dst, decision=Decision.PASS, run_id="r", attempt=0, subjects=()):
    body = VerdictBody(
        run_id=run_id,
        gate_from=src,
        gate_to=dst,
        attempt=attempt,
        decision=decision,
        checks=(CheckResult(name="c", passed=decision == Decision.PASS),),
        subject_hashes=tuple(sorted(subjects)),
        policy_hash="p",
        auditor_version="t",
    )
    return SignedVerdict(body=body, signature=key.sign(canonical_json(body).encode()), key_id=key.key_id)


def test_transition_table_is_total_and_terminal_states_are_sinks():
    assert set(TRANSITIONS) == set(State)
    for s in TERMINAL_STATES:
        assert allowed_next(s) == frozenset()
    for s in set(State) - TERMINAL_STATES:
        assert State.FAILED in allowed_next(s) and State.ROLLED_BACK in allowed_next(s)
    assert not is_legal(State.INGEST, State.MONITOR)
    assert (State.INGEST, State.HYGIENE) in AUDITED_TRANSITIONS


def test_guard_is_pure_and_enforces_contracts(key):
    v = _verdict(key, State.INGEST, State.HYGIENE, subjects=("a",))
    kw = dict(run_id="r", verdict=v, verifying_key=key.verifying_key, evidence_hashes=("a",), attempt=0)
    assert guard(State.INGEST, State.HYGIENE, **kw).allowed
    assert guard(State.INGEST, State.HYGIENE, **kw) == guard(State.INGEST, State.HYGIENE, **kw)
    assert not guard(State.INGEST, State.HYGIENE, **{**kw, "verdict": None}).allowed
    assert "replay" in guard(State.INGEST, State.HYGIENE, **{**kw, "run_id": "other"}).reason
    assert "replay" in guard(State.INGEST, State.HYGIENE, **{**kw, "attempt": 1}).reason
    assert "cover" in guard(State.INGEST, State.HYGIENE, **{**kw, "evidence_hashes": ("b",)}).reason
    assert not guard(State.INGEST, State.MONITOR, **kw).allowed
    assert guard(State.INGEST, State.FAILED, **{**kw, "verdict": None}).allowed


def test_forged_and_foreign_signatures_rejected(key):
    other = SigningKey.from_seed(b"\x09" * 32)
    forged = _verdict(other, State.INGEST, State.HYGIENE)
    sm = StateMachine("r", key.verifying_key)
    with pytest.raises(GateBlockedError, match="unknown auditor key"):
        sm.transition(State.HYGIENE, reason="x", verdict=forged)
    good = _verdict(key, State.INGEST, State.HYGIENE)
    tampered = good.model_copy(update={"signature": "00" * 64})
    with pytest.raises(GateBlockedError, match="invalid auditor signature"):
        sm.transition(State.HYGIENE, reason="x", verdict=tampered)


def test_block_verdict_blocks(key):
    sm = StateMachine("r", key.verifying_key)
    with pytest.raises(GateBlockedError, match="BLOCK"):
        sm.transition(
            State.HYGIENE, reason="x", verdict=_verdict(key, State.INGEST, State.HYGIENE, Decision.BLOCK)
        )
    with pytest.raises(InvalidTransitionError):
        sm.transition(State.MONITOR, reason="skip")
    assert sm.state == State.INGEST and not sm.records


def test_log_chain_resume_and_tamper_detection(tmp_path, key):
    log = tmp_path / "t.jsonl"
    sm = StateMachine("r", key.verifying_key, log)
    sm.transition(
        State.HYGIENE,
        reason="ok",
        verdict=_verdict(key, State.INGEST, State.HYGIENE, subjects=("a",)),
        outputs={"x": "a"},
    )
    sm.transition(
        State.BASELINE_EVAL,
        reason="ok",
        verdict=_verdict(key, State.HYGIENE, State.BASELINE_EVAL, subjects=("a",)),
        outputs={"x": "a"},
    )
    resumed = StateMachine("r", key.verifying_key, log)
    assert resumed.state == State.BASELINE_EVAL and resumed.head_hash == sm.head_hash
    assert resumed.bindings() == {"x": "a"}
    lines = log.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["reason"] = "evil"
    log.write_text(json.dumps(rec) + "\n" + lines[1] + "\n")
    with pytest.raises(IntegrityError, match="hash chain"):
        StateMachine("r", key.verifying_key, log)
    log.write_text(lines[0] + "\n")
    with pytest.raises(IntegrityError, match="seq/run"):
        StateMachine("another-run", key.verifying_key, log)


def test_illegal_history_detected(tmp_path, key):
    log = tmp_path / "t.jsonl"
    sm = StateMachine("r", key.verifying_key, log)
    sm.transition(State.FAILED, reason="boom")
    assert sm.terminal
    # Rewrite the record as INGEST->MONITOR with a valid self-consistent hash.
    rec = sm.records[0].model_copy(update={"to_state": State.MONITOR})
    rec = rec.model_copy(update={"record_hash": rec.compute_hash()})
    log.write_text(canonical_json(rec) + "\n")
    with pytest.raises(IntegrityError, match="illegal history"):
        StateMachine("r", key.verifying_key, log)


def test_auditor_store_is_read_only(tmp_path):
    ro = ReadOnlyStore(ArtifactStore(tmp_path))
    assert not hasattr(ro, "put") and not hasattr(ro, "put_payload")
    with pytest.raises(AttributeError):
        ro.x = 1


def test_auditor_fails_closed_on_unknown_gate_and_missing_evidence(tmp_path, cfg, key):
    aud = Auditor(cfg, ArtifactStore(tmp_path), key)
    v = aud.review(GateEvidence(cfg.run_id, State.COMPLETED, State.FAILED, 0, {}))
    assert v.body.decision == Decision.BLOCK and any(c.name == "gate.known" for c in v.body.checks)
    v = aud.review(GateEvidence(cfg.run_id, State.INGEST, State.HYGIENE, 0, {}))
    assert v.body.decision == Decision.BLOCK
    v = aud.review(GateEvidence("other-run", State.INGEST, State.HYGIENE, 0, {}))
    assert any(c.name == "gate.run_id" and not c.passed for c in v.body.checks)
    v = aud.review(GateEvidence(cfg.run_id, State.GATE_REVIEW, State.ROUTE_PROMOTE, 0, {}))
    assert v.body.decision == Decision.BLOCK
    assert any(c.name == "promotion.evaluation" for c in v.body.checks)
