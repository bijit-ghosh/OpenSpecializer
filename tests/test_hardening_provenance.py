"""In-flight budgets, must-pass suites, check catalog/explain, attestations, key rotation,
examples and config backward compatibility (v0.5)."""

from __future__ import annotations

import base64
import json
import re
import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from openspecializer.attest import attest, build_statement, check_against_run, verify_envelope
from openspecializer.auditor.auditor import chk_must_pass
from openspecializer.auditor.catalog import CATALOG, describe, render_markdown
from openspecializer.cli import main
from openspecializer.core.budget import BudgetMeter, MeteredClient
from openspecializer.core.config import load_config
from openspecializer.core.errors import BudgetExceededError, IntegrityError
from openspecializer.core.schemas import StageBudget
from openspecializer.core.signing import SigningKey
from openspecializer.core.states import State
from openspecializer.engine import Engine
from openspecializer.modeling import ReferenceModel
from openspecializer.ops import explain_run
from openspecializer.registry import Registry
from openspecializer.report import build_report
from openspecializer.report import render_markdown as card
from openspecializer.verify import parse_keys, trusted_key_for
from tests.conftest import make_cfg

ROOT = Path(__file__).resolve().parents[1]
RELEASE = SigningKey.from_seed(b"\x0e" * 32)


# --------------------------------------------------------------------------------------------
# In-flight budget enforcement
# --------------------------------------------------------------------------------------------


def test_metered_client_checks_budget_before_each_call(cfg):
    now = [0.0]
    meter = BudgetMeter(
        "X", StageBudget(max_cost_usd=1, max_wall_seconds=5, max_tokens=10), clock=lambda: now[0]
    )
    inner = ReferenceModel(_spec(cfg))
    client = meter.guard(inner)
    assert isinstance(client, MeteredClient) and client.variant_id == inner.variant_id
    assert client.describe()["variant_id"] == inner.variant_id  # attribute delegation
    client.predict("refund please")
    now[0] = 6.0
    with pytest.raises(BudgetExceededError, match="wall"):
        client.predict("refund please")


def _spec(cfg):
    from openspecializer.modeling import VariantSpec

    return VariantSpec(base_model=cfg.base_model, labels=cfg.task.labels)


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_stage_aborts_mid_evaluation_when_deadline_passes(data_dir, key, tmp_path):
    base = make_cfg(data_dir, name="deadline", adapt={"methods": ["lora"]})
    budgets = dict(base.budgets)
    budgets[State.BASELINE_EVAL] = budgets[State.BASELINE_EVAL].model_copy(
        update={"max_wall_seconds": 10.0, "max_retries": 0}
    )
    cfg = base.model_copy(update={"budgets": budgets})
    clock = _Clock()
    calls = []

    class Slow:
        def __init__(self, spec):
            self.inner = ReferenceModel(spec)
            self.variant_id = self.inner.variant_id

        def predict(self, text):
            calls.append(1)
            clock.t += 1.0  # every remote call takes "one second"
            return self.inner.predict(text)

    with Engine(cfg, tmp_path, auditor_key=key, model_factory=Slow, clock=clock) as eng:
        res = eng.run()
    test_n = len(eng.store.load(res.bindings["split:test"]))
    assert res.final_state == State.FAILED
    assert "BudgetExceededError" in eng.sm.records[-1].reason
    assert len(calls) <= 12 < test_n  # aborted at the deadline, not after the whole split


# --------------------------------------------------------------------------------------------
# Must-pass regression suite
# --------------------------------------------------------------------------------------------


def _suite(tmp_path, rows, name="must.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def _golden(cfg):
    return [json.loads(x) for x in Path(cfg.dataset.golden_path).read_text().splitlines()]


def _with_suite(cfg, path, name, **gates):
    return make_cfg(
        Path(cfg.dataset.path).parent,
        name=name,
        adapt={"methods": ["lora"]},
        dataset={**cfg.dataset.model_dump(), "must_pass_path": path},
        gates={**cfg.gates.model_dump(), **gates},
    )


def test_must_pass_suite_gates_promotion(cfg, key, tmp_path):
    golden = _golden(cfg)
    ok_cfg = _with_suite(cfg, _suite(tmp_path, golden[:5]), "mp-ok", must_pass_mode="no_regression")
    with Engine(ok_cfg, tmp_path / "a", auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.COMPLETED, res.blocked_by
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    mp = next(c for c in gate.body.checks if c.name == "promotion.must_pass")
    assert mp.passed and mp.observed["n"] == 5 and mp.observed["mode"] == "no_regression"
    # A deliberately wrong "critical case": the candidate cannot pass it, so mode=all blocks.
    wrong = [
        {
            **golden[0],
            "id": "mp-wrong",
            "label": "shipping" if golden[0]["label"] != "shipping" else "billing",
        }
    ]
    bad_cfg = _with_suite(cfg, _suite(tmp_path, wrong, "wrong.jsonl"), "mp-bad")
    with Engine(bad_cfg, tmp_path / "b", auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["promotion.must_pass"]
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    assert next(c for c in gate.body.checks if c.name == "promotion.must_pass").observed["failing_ids"] == [
        "mp-wrong"
    ]


def test_must_pass_cases_are_decontaminated_from_training(cfg, key, tmp_path):
    raw = [json.loads(x) for x in Path(cfg.dataset.path).read_text().splitlines()]
    suite = [r for r in raw if r.get("label") and r.get("input")][:8]
    c2 = _with_suite(cfg, _suite(tmp_path, suite), "mp-leak", must_pass_mode="no_regression")
    with Engine(c2, tmp_path / "w", auditor_key=key) as eng:
        res = eng.run(max_steps=2)
    rep = eng.store.load(res.bindings["hygiene:report"])
    assert rep["removed"]["contamination"] >= len(suite)
    train_inputs = {r["input"] for r in eng.store.load(res.bindings["split:train"])}
    assert not train_inputs & {r["input"] for r in suite}


def test_malformed_must_pass_suite_fails_closed(cfg, key, tmp_path):
    for rows, name in (
        ([{"id": "a", "input": "x"}], "missing"),
        ([], "empty"),
        ([_golden(cfg)[0]] * 2, "dup"),
    ):
        c2 = _with_suite(cfg, _suite(tmp_path, rows, f"{name}.jsonl"), f"mp-{name}")
        with Engine(c2, tmp_path / name, auditor_key=key) as eng:
            res = eng.run()
        assert res.final_state == State.FAILED and "DataContractError" in eng.sm.records[-1].reason


def test_must_pass_check_fail_closed_without_evidence(cfg, tmp_path):
    c2 = _with_suite(cfg, _suite(tmp_path, _golden(cfg)[:1]), "mp-unit")
    r = chk_must_pass(SimpleNamespace(cfg=c2, ev=SimpleNamespace(bindings={})))
    assert not r.passed and "fail-closed" in r.message
    assert chk_must_pass(SimpleNamespace(cfg=cfg, ev=SimpleNamespace(bindings={}))).passed


# --------------------------------------------------------------------------------------------
# Check catalog and explain
# --------------------------------------------------------------------------------------------


def _emitted_check_names() -> set[str]:
    src = (ROOT / "openspecializer/auditor/auditor.py").read_text()
    src += (ROOT / "openspecializer/policy.py").read_text()
    names = set(re.findall(r'_ok\(\s*"([a-z_]+\.[a-z_.]+)"', src))
    names |= set(
        re.findall(
            r'^\s+"((?:promotion|safety|fairness|governance|monitor|route|shadow|hygiene|'
            r'adapt|budget|ingest|baseline|interpretability)\.[a-z_.]+)",$',
            src,
            re.M,
        )
    )
    names |= set(re.findall(r'@register_check\("(policy\.[a-z_]+)"\)', src))
    return names


def test_catalog_covers_every_emitted_check():
    names = _emitted_check_names()
    assert len(names) >= 35
    missing = sorted(names - set(CATALOG))
    assert not missing, f"add these checks to openspecializer/auditor/catalog.py: {missing}"
    assert describe("no.such") is None


def test_checks_doc_is_up_to_date():
    assert (ROOT / "docs/CHECKS.md").read_text() == render_markdown(), "run `make docs`"


def test_runtime_checks_are_catalogued(completed_run):
    _, res = completed_run
    seen = {c.name for v in res.verdicts for c in v.body.checks}
    assert seen <= set(CATALOG)


def test_explain_and_how_to_fix(completed_run, data_dir, key, tmp_path, capsys):
    eng, _ = completed_run
    ok = explain_run(eng.workdir)
    assert ok["summary"].startswith("promoted") and all(not f["blocking"] for f in ok["findings"])
    strict = make_cfg(data_dir, name="explain-strict", gates={"min_effect_size": 0.99})
    with Engine(strict, tmp_path, auditor_key=key) as e2:
        e2.run()
    bad = explain_run(e2.workdir)
    assert (
        bad["summary"].startswith("ROLLED_BACK: blocked by") and "promotion.min_effect_size" in bad["summary"]
    )
    f = next(x for x in bad["findings"] if x["check"] == "promotion.min_effect_size")
    assert f["blocking"] and f["remediation"] == CATALOG["promotion.min_effect_size"].remediation
    assert main(["explain", str(e2.workdir)]) == 0
    text = capsys.readouterr().out
    assert "[BLOCK] promotion.min_effect_size" in text and "fix:" in text
    assert main(["explain", str(e2.workdir), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "ROLLED_BACK"
    assert "## How to fix" in card(build_report(e2.workdir))


# --------------------------------------------------------------------------------------------
# Attestations
# --------------------------------------------------------------------------------------------


def test_attestation_roundtrip_and_tamper(completed_run, key, tmp_path):
    eng, res = completed_run
    env = attest(eng.workdir, RELEASE)
    st = verify_envelope(env, [RELEASE.verifying_key])
    p = st["predicate"]
    assert p["promoted"] and p["run_id"] == eng.cfg.run_id and p["transition_log_head"] == res.head_hash
    assert p["promotion_verdict"]["decision"] == "PASS"
    names = {s["name"].split("/", 1)[1] for s in st["subject"]}
    assert names == {"variant:candidate", "routing:policy", "eval:candidate", "monitor:report"}
    digest = st["subject"][0]["digest"]["sha256"]
    assert (eng.workdir / "artifacts" / "objects" / digest).exists()
    check_against_run(st, eng.workdir)
    assert build_statement(eng.workdir) == st  # deterministic
    with pytest.raises(IntegrityError, match="trusted key"):
        verify_envelope(env, [key.verifying_key])
    forged = dict(
        env,
        payload=base64.standard_b64encode(
            base64.standard_b64decode(env["payload"]).replace(b"true", b"fals")
        ).decode(),
    )
    with pytest.raises(IntegrityError, match="trusted key"):
        verify_envelope(forged, [RELEASE.verifying_key])
    with pytest.raises(IntegrityError, match="payload type"):
        verify_envelope({**env, "payloadType": "text/plain"}, [RELEASE.verifying_key])
    with pytest.raises(IntegrityError, match="malformed"):
        verify_envelope({"payloadType": env["payloadType"], "payload": "%%%"}, [RELEASE.verifying_key])
    other = SigningKey.from_seed(b"\x0f" * 32)
    wrong_type = {**st, "predicateType": "urn:other"}
    from openspecializer.attest import sign_statement

    with pytest.raises(IntegrityError, match="not an OpenSpecializer"):
        verify_envelope(sign_statement(wrong_type, other), [other.verifying_key])
    # A statement for one run does not match another run's directory.
    tampered = json.loads(json.dumps(st))
    tampered["predicate"]["final_state"] = "ROLLED_BACK"
    with pytest.raises(IntegrityError, match="final_state"):
        check_against_run(tampered, eng.workdir)
    tampered["subject"][0]["digest"]["sha256"] = "0" * 64
    with pytest.raises(IntegrityError, match="subjects"):
        check_against_run(tampered, eng.workdir)


def test_attestation_cli(completed_run, data_dir, key, tmp_path, capsys):
    eng, _ = completed_run
    (tmp_path / "rel.pem").write_bytes(RELEASE.to_pem())
    pub = RELEASE.verifying_key.to_bytes().hex()
    att = tmp_path / "att.json"
    assert main(["attest", str(eng.workdir), "--key", str(tmp_path / "rel.pem"), "--out", str(att)]) == 0
    capsys.readouterr()
    retired = SigningKey.from_seed(b"\x01" * 32).verifying_key.to_bytes().hex()
    rotated = f"{retired},{pub}"
    args = [
        "verify-attestation",
        str(att),
        "--pubkey",
        rotated,
        "--run-dir",
        str(eng.workdir),
        "--require-promoted",
    ]
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] and out["promoted"] and out["matched_run_dir"]
    strict = make_cfg(data_dir, name="attest-rb", gates={"min_effect_size": 0.99})
    with Engine(strict, tmp_path / "rb", auditor_key=key) as e2:
        e2.run()
    assert (
        main(
            [
                "attest",
                str(e2.workdir),
                "--key",
                str(tmp_path / "rel.pem"),
                "--out",
                str(tmp_path / "rb.json"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["verify-attestation", str(tmp_path / "rb.json"), "--pubkey", pub, "--require-promoted"]) == 6
    capsys.readouterr()
    assert main(["verify-attestation", str(att), "--pubkey", key.verifying_key.to_bytes().hex()]) == 1
    # Unverifiable runs are never attested.
    d = tmp_path / "copy"
    shutil.copytree(eng.workdir, d)
    (d / "transitions.jsonl").write_text(
        (d / "transitions.jsonl").read_text().replace("auditor PASS", "auditor pass", 1)
    )
    with pytest.raises(IntegrityError):
        attest(d, RELEASE)


# --------------------------------------------------------------------------------------------
# Trusted key sets (auditor key rotation)
# --------------------------------------------------------------------------------------------


def test_trusted_key_sets(completed_run, key, tmp_path, capsys):
    eng, _ = completed_run
    old = SigningKey.from_seed(b"\x02" * 32).verifying_key
    keys = [old, key.verifying_key]
    assert trusted_key_for(eng.workdir, keys).key_id == key.key_id
    with pytest.raises(IntegrityError, match="not in the trusted set"):
        trusted_key_for(eng.workdir, [old])
    with pytest.raises(IntegrityError, match="no trusted"):
        parse_keys(" , ")
    e = Registry(tmp_path / "r.jsonl").register(eng.workdir, keys)
    assert e.auditor_key_id == key.key_id
    with pytest.raises(IntegrityError, match="not in the trusted set"):
        Registry(tmp_path / "r2.jsonl").register(eng.workdir, [old])
    spec = f"{old.to_bytes().hex()},{key.verifying_key.to_bytes().hex()}"
    assert main(["verify", str(eng.workdir), "--pubkey", spec]) == 0
    capsys.readouterr()
    assert main(["verify", str(eng.workdir), "--pubkey", old.to_bytes().hex()]) == 1


# --------------------------------------------------------------------------------------------
# Examples and backward compatibility
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("script", ["quickstart", "custom_policy_and_harness", "remote_model"])
def test_examples_run(script, tmp_path, capsys):
    from openspecializer.policy import unregister_check

    mod = runpy.run_path(str(ROOT / "examples" / f"{script}.py"), run_name="example")
    try:
        assert mod["main"](tmp_path) == 0
    finally:
        unregister_check("acme.escalations_never_missed_more")
    assert capsys.readouterr().out


@pytest.mark.parametrize("fixture", ["config_v0_1_0.yaml", "config_v0_3_0.yaml"])
def test_old_configs_still_load(fixture):
    cfg = load_config(ROOT / "tests" / "fixtures" / fixture)
    assert cfg.name == "support-triage" and cfg.run_id.startswith("run-support-triage-")
    # New controls default to their documented, fail-safe values.
    assert cfg.gates.redteam and cfg.governance.quorum == 0 and cfg.dataset.must_pass_path is None
