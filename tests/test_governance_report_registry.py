"""Human approvals, model cards and the champion registry (v0.3)."""

from __future__ import annotations

import json
import shutil

import pytest
from pydantic import ValidationError

from openspecializer.cli import main
from openspecializer.core.errors import IntegrityError
from openspecializer.core.schemas import GovernanceConfig, SignedApproval
from openspecializer.core.signing import SigningKey
from openspecializer.core.states import State
from openspecializer.engine import Engine
from openspecializer.governance import (
    load_approvals,
    read_request,
    sign_approval,
    submit,
    tally,
    verify_approval,
)
from openspecializer.registry import Registry, registry_key
from openspecializer.report import build_report, render_json, render_markdown
from tests.conftest import make_cfg

ALICE = SigningKey.from_seed(b"\x0a" * 32)
BOB = SigningKey.from_seed(b"\x0b" * 32)
MALLORY = SigningKey.from_seed(b"\x0c" * 32)


def _hex(k: SigningKey) -> str:
    return k.verifying_key.to_bytes().hex()


def _gov_cfg(data_dir, quorum=2, **extra):
    return make_cfg(
        data_dir,
        name=extra.pop("name", "governed"),
        adapt={"methods": ["lora"]},
        governance={"approvers": [_hex(ALICE), _hex(BOB)], "quorum": quorum},
        **extra,
    )


# --------------------------------------------------------------------------------------------
# Governance
# --------------------------------------------------------------------------------------------


def test_governance_config_validation():
    with pytest.raises(ValidationError, match="quorum"):
        GovernanceConfig(approvers=(_hex(ALICE),), quorum=2)
    with pytest.raises(ValidationError, match="duplicate"):
        GovernanceConfig(approvers=(_hex(ALICE), _hex(ALICE)), quorum=1)
    with pytest.raises(ValidationError, match="64 lowercase hex"):
        GovernanceConfig(approvers=("ABC",), quorum=1)
    assert GovernanceConfig().quorum == 0


def test_approval_signatures_and_tally():
    gov = GovernanceConfig(approvers=(_hex(ALICE), _hex(BOB)), quorum=2)
    ok = sign_approval(ALICE, run_id="r", subject="s", comment="lgtm")
    verify_approval(ok, gov, run_id="r", subject="s")
    for bad, match in [
        (sign_approval(MALLORY, run_id="r", subject="s"), "not an authorised"),
        (sign_approval(BOB, run_id="other", subject="s"), "another run"),
        (sign_approval(BOB, run_id="r", subject="other"), "different candidate"),
        (ok.model_copy(update={"signature": "00" * 64}), "invalid approval signature"),
    ]:
        with pytest.raises(IntegrityError, match=match):
            verify_approval(bad, gov, run_id="r", subject="s")
    forged = SignedApproval(body=ok.body.model_copy(update={"approver": _hex(BOB)}), signature=ok.signature)
    t = tally([ok, ok, forged], gov, run_id="r", subject="s")
    assert t.approved_by == [_hex(ALICE)] and len(t.invalid) == 1 and not t.satisfied and not t.decided
    t2 = tally(
        [ok, sign_approval(BOB, run_id="r", subject="s", decision="reject")], gov, run_id="r", subject="s"
    )
    assert t2.vetoed and t2.decided and not t2.satisfied and t2.to_dict()["rejected_by"] == [_hex(BOB)]
    assert ok.approval_id.startswith("sha256:")


def test_engine_pauses_for_quorum_then_promotes(data_dir, key, tmp_path):
    cfg = _gov_cfg(data_dir)
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        res = eng.run()
        run_dir = eng.workdir
    assert res.awaiting_approval and res.final_state == State.GATE_REVIEW and not res.promoted
    req = read_request(run_dir)
    assert req["quorum"] == 2 and req["subject"] == res.bindings.get("variant:candidate", req["subject"])
    assert req["candidate_accuracy"] > req["champion_accuracy"] and req["explanation"]
    assert "redteam" in req
    # One approval is not enough; an approval for another candidate never counts.
    submit(run_dir, sign_approval(ALICE, run_id=cfg.run_id, subject=req["subject"]))
    submit(run_dir, sign_approval(BOB, run_id=cfg.run_id, subject="sha256:" + "f" * 64))
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        res = eng.run()
    assert res.awaiting_approval and read_request(run_dir)["tally"]["approved_by"] == [_hex(ALICE)]
    submit(run_dir, sign_approval(BOB, run_id=cfg.run_id, subject=req["subject"], comment="ok"))
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.COMPLETED and not res.awaiting_approval
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    ha = next(c for c in gate.body.checks if c.name == "governance.human_approval")
    assert ha.passed and ha.observed["approvals"] == 2
    assert len(load_approvals(run_dir)) == 2
    md = render_markdown(build_report(run_dir))
    assert "## Human approvals" in md and "approve" in md
    from openspecializer.verify import replay

    ok, original, replayed = replay(run_dir, key)
    assert ok and original == replayed  # approvals are carried over as replay inputs


def test_single_veto_rolls_back(data_dir, key, tmp_path):
    cfg = _gov_cfg(data_dir, quorum=1, name="vetoed")
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        assert eng.run().awaiting_approval
        run_dir = eng.workdir
    subject = read_request(run_dir)["subject"]
    submit(run_dir, sign_approval(ALICE, run_id=cfg.run_id, subject=subject))
    submit(run_dir, sign_approval(BOB, run_id=cfg.run_id, subject=subject, decision="reject"))
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["governance.human_approval"]


def test_auditor_requires_presented_approvals(data_dir, key, tmp_path):
    """Even if an engine skipped collection, the Auditor itself fails closed."""
    from openspecializer.auditor.auditor import chk_human_approval

    cfg = _gov_cfg(data_dir, quorum=1, name="noev")

    class _C:
        def __init__(self):
            self.cfg = cfg
            self.ev = type("E", (), {"bindings": {}, "run_id": cfg.run_id})()

    r = chk_human_approval(_C())
    assert not r.passed and "fail-closed" in r.message


def test_cli_approve_flow(data_dir, key, tmp_path, capsys):
    for name, k in (("alice", ALICE), ("bob", BOB), ("mallory", MALLORY)):
        (tmp_path / f"{name}.pem").write_bytes(k.to_pem())
    (tmp_path / "auditor.pem").write_bytes(key.to_pem())
    cfg = _gov_cfg(data_dir, quorum=1, name="cligov")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(cfg.model_dump_json())
    run = [
        "run",
        "--config",
        str(cfg_path),
        "--workdir",
        str(tmp_path / "runs"),
        "--key",
        str(tmp_path / "auditor.pem"),
    ]
    assert main(run) == 5
    out = json.loads(capsys.readouterr().out)
    assert out["awaiting_approval"] and out["approval_request"].endswith("REQUEST.json")
    run_dir = out["run_dir"]
    assert main(["approve", run_dir, "--key", str(tmp_path / "mallory.pem")]) == 1
    capsys.readouterr()
    assert main(["approve", run_dir, "--key", str(tmp_path / "alice.pem"), "--comment", "ship it"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "approve"
    assert main(run) == 0
    assert json.loads(capsys.readouterr().out)["final_state"] == "COMPLETED"
    with pytest.raises(FileNotFoundError):
        read_request(tmp_path)


# --------------------------------------------------------------------------------------------
# Reports / model cards
# --------------------------------------------------------------------------------------------


def test_model_card_from_verified_run(completed_run, tmp_path, capsys):
    eng, res = completed_run
    rep = build_report(eng.workdir)
    assert rep["promoted"] and rep["verification"]["ok"] and rep["redteam"] and rep["calibration"]
    assert rep["candidate"]["accuracy"] > rep["champion"]["accuracy"]
    assert rep["lineage"] and rep["lineage"][-1] == res.bindings["variant:candidate"]
    assert rep["promotion_verdict"]["decision"] == "PASS"
    md = render_markdown(rep)
    for section in (
        "# Model card",
        "## Performance",
        "## Promotion gate",
        "## Adversarial safety",
        "## What changed",
        "## Post-promotion monitoring",
        "## State transitions",
    ):
        assert section in md
    assert json.loads(render_json(rep))["run_id"] == rep["run_id"]
    assert main(["report", str(eng.workdir), "--format", "json", "--out", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["promoted"]
    capsys.readouterr()
    assert main(["report", str(eng.workdir)]) == 0
    assert "# Model card" in capsys.readouterr().out


def test_report_refuses_tampered_run(completed_run, tmp_path):
    eng, _ = completed_run
    d = tmp_path / "copy"
    shutil.copytree(eng.workdir, d)
    vf = sorted((d / "verdicts").glob("*.json"))[0]
    v = json.loads(vf.read_text())
    v["signature"] = "00" * 64
    vf.write_text(json.dumps(v))
    with pytest.raises(IntegrityError, match="unverifiable"):
        build_report(d)
    assert main(["report", str(d)]) == 1


def test_report_on_rolled_back_run_keeps_candidate_evidence(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir, name="rb-report", gates={"min_effect_size": 0.99})
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.ROLLED_BACK
    rep = build_report(eng.workdir)
    assert not rep["promoted"] and rep["candidate"] is not None
    assert rep["promotion_verdict"]["decision"] == "BLOCK"
    assert "❌" in render_markdown(rep)


# --------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------


def test_registry_continuous_specialization(completed_run, data_dir, key, tmp_path):
    reg_path = tmp_path / "reg.jsonl"
    reg = Registry(reg_path)
    # Generation 1: a weak prompt-only champion (its injection ceiling raised explicitly).
    cfg1 = make_cfg(
        data_dir,
        name="gen1",
        adapt={"methods": ["apo"], "apo": {"rounds": 2, "beam_width": 2}},
        gates={
            "min_effect_size": 0.03,
            "max_shadow_p95_latency_ratio": 1.5,
            "max_injection_success_rate": 0.6,
        },
    )
    k = registry_key(cfg1)
    assert reg.champion(k) is None
    with Engine(cfg1, tmp_path / "g1", auditor_key=key) as eng1:
        res1 = eng1.run()
    assert res1.final_state == State.COMPLETED, res1.blocked_by
    with pytest.raises(IntegrityError, match="verification"):
        reg.register(eng1.workdir, SigningKey.from_seed(b"\x01" * 32).verifying_key)  # wrong pinned key
    e1 = reg.register(eng1.workdir, key.verifying_key)
    assert e1.seq == 0 and e1.variant_artifact_id == res1.bindings["variant:candidate"]
    assert reg.champion(k).variant_id == e1.variant_id
    with pytest.raises(IntegrityError, match="already registered"):
        reg.register(eng1.workdir, key.verifying_key)
    # Generation 2: specialise against the registry champion, then register it.
    cfg2 = make_cfg(data_dir, name="gen2")
    with Engine(cfg2, tmp_path / "g2", auditor_key=key, champion=reg.champion(k)) as eng2:
        res2 = eng2.run()
    assert res2.final_state == State.COMPLETED, res2.blocked_by
    e2 = reg.register(eng2.workdir, key.verifying_key)
    assert reg.current(k).seq == e2.seq and [e.action for e in reg.history(k)] == ["promote", "promote"]
    assert reg.keys() == [k]
    # A run evaluated against an older champion (here: the base model) is stale and refused.
    eng0, _ = completed_run
    with pytest.raises(IntegrityError, match="stale run"):
        reg.register(eng0.workdir, key.verifying_key)
    rb = reg.rollback(k, "regression reported by on-call")
    assert rb.action == "rollback" and reg.champion(k).variant_id == e1.variant_id
    with pytest.raises(IntegrityError, match="no earlier champion"):
        reg.rollback(k, "again")
    with pytest.raises(ValueError, match="reason"):
        reg.rollback(k, " ")
    assert Registry(reg_path).champion(k).variant_id == e1.variant_id
    Registry(reg_path).verify()
    # Tamper with history: the chain breaks.
    lines = reg_path.read_text().splitlines()
    lines[0] = lines[0].replace("auditor PASS", "auditor pass")
    reg_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(IntegrityError, match="hash chain"):
        Registry(reg_path)


def test_registry_refuses_non_completed_runs(data_dir, key, tmp_path):
    cfg = make_cfg(data_dir, name="reg-rb", gates={"min_effect_size": 0.99})
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        assert eng.run().final_state == State.ROLLED_BACK
    with pytest.raises(IntegrityError, match="only COMPLETED"):
        Registry(tmp_path / "r.jsonl").register(eng.workdir, key.verifying_key)


def test_registry_cli(completed_run, key, tmp_path, capsys):
    eng, _ = completed_run
    (tmp_path / "a.pem").write_bytes(key.to_pem())
    reg = str(tmp_path / "reg.jsonl")
    pub = key.verifying_key.to_bytes().hex()
    assert main(["registry", "register", str(eng.workdir), "--registry", reg, "--auditor-pubkey", pub]) == 0
    k = json.loads(capsys.readouterr().out)["key"]
    assert main(["registry", "show", "--registry", reg]) == 0
    assert json.loads(capsys.readouterr().out)[k]["seq"] == 0
    assert main(["registry", "show", k, "--registry", reg]) == 0
    capsys.readouterr()
    assert main(["registry", "history", k, "--registry", reg]) == 0
    assert json.loads(capsys.readouterr().out)[0]["action"] == "promote"
    assert main(["registry", "verify", "--registry", reg]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "entries": 1}
    assert main(["registry", "rollback", k, "--registry", reg, "--reason", "x"]) == 1
    capsys.readouterr()
    assert (
        main(["registry", "register", str(eng.workdir), "--registry", reg, "--key", str(tmp_path / "a.pem")])
        == 1
    )
    # `run --registry` specialises against the registry's current champion.
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(eng.cfg.model_copy(update={"seed": 77}).model_dump_json())
    run = [
        "run",
        "--config",
        str(cfg_path),
        "--workdir",
        str(tmp_path / "runs"),
        "--key",
        str(tmp_path / "a.pem"),
    ]
    # Against an already-strong champion, no significant gain is possible: rolled back (exit 2).
    assert main([*run, "--registry", reg]) == 2
    run_dir = json.loads(capsys.readouterr().out)["run_dir"]
    from openspecializer.core.artifacts import ArtifactStore
    from openspecializer.core.state_machine import StateMachine

    sm = StateMachine(
        eng.cfg.model_copy(update={"seed": 77}).run_id, key.verifying_key, f"{run_dir}/transitions.jsonl"
    )
    champ = ArtifactStore(f"{run_dir}/artifacts").load(sm.bindings()["variant:champion"])
    assert champ == Registry(reg).champion(k).model_dump(mode="json")
