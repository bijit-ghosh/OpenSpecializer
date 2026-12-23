"""Power, fairness, canary ramp, resilient clients, cascades, evidence bundles and ops (v0.4)."""

from __future__ import annotations

import io
import json
import tarfile
import urllib.error
from email.message import Message
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openspecializer.auditor.auditor import _chk_fairness, _chk_power, chk_monitor
from openspecializer.bundle import MANIFEST, export_bundle, import_bundle
from openspecializer.cli import main
from openspecializer.clients import OpenAICompatibleClient, openai_compatible_factory
from openspecializer.core.errors import IntegrityError
from openspecializer.core.schemas import MonitorConfig, Severity
from openspecializer.core.states import State
from openspecializer.engine import Engine
from openspecializer.evaluation.drift import drift_alarms
from openspecializer.evaluation.fairness import group_report
from openspecializer.evaluation.power import (
    mcnemar_power,
    mcnemar_sample_size,
    minimum_detectable_effect,
    power_report,
)
from openspecializer.modeling import VariantSpec
from openspecializer.ops import diff_runs, plan_summary, prometheus_metrics, run_status
from openspecializer.resilience import CircuitBreaker, RateLimiter, RetryPolicy, retry_after_seconds
from openspecializer.routing.cascade import optimize_cascade
from openspecializer.verify import verify_run_dir
from tests.conftest import make_cfg

LABELS = ("billing", "technical", "account", "shipping", "escalate")
OOD = [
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
    "walnut",
    "zephyr",
]


# --------------------------------------------------------------------------------------------
# Power
# --------------------------------------------------------------------------------------------


def test_power_math():
    n = mcnemar_sample_size(0.05, 0.2, alpha=0.05, power=0.8)
    assert 600 < n < 700  # textbook value for d=0.05, psi=0.2 is ~ 621
    assert mcnemar_power(n, 0.05, 0.2) == pytest.approx(0.8, abs=0.01)
    assert mcnemar_power(10 * n, 0.05, 0.2) > mcnemar_power(n, 0.05, 0.2) > mcnemar_power(n // 4, 0.05, 0.2)
    assert mcnemar_power(0, 0.05, 0.2) == 0.0
    mde = minimum_detectable_effect(n, 0.2)
    assert mde == pytest.approx(0.05, abs=0.002)
    assert minimum_detectable_effect(0, 0.2) == 1.0
    assert minimum_detectable_effect(5, 0.01) == pytest.approx(0.01)  # cannot reach power: capped
    # The discordant share is never below the effect itself.
    assert mcnemar_sample_size(0.1, 0.0) == mcnemar_sample_size(0.1, 0.1)
    for kw, match in [
        ({"effect": 0.0}, "effect"),
        ({"alpha": 1.0}, "alpha"),
        ({"discordance": 2.0}, "discordance"),
    ]:
        args = {"effect": 0.05, "discordance": 0.2, "alpha": 0.05} | kw
        with pytest.raises(ValueError, match=match):
            mcnemar_sample_size(**args)
    with pytest.raises(ValueError, match="power"):
        mcnemar_sample_size(0.05, 0.2, power=1.0)
    rep = power_report([1, 0, 1, 1], [1, 1, 1, 0], effect=0.03, alpha=0.05, target_power=0.8)
    assert rep.n == 4 and rep.discordance == 0.5 and not rep.adequate and rep.required_n > 4
    assert power_report([], [], effect=0.03, alpha=0.05, target_power=0.8).power == 0.0


def test_power_check_is_advisory(cfg):
    small = SimpleNamespace(
        champ=SimpleNamespace(correct=(1.0, 0.0) * 10), cand=SimpleNamespace(correct=(1.0, 1.0) * 10)
    )
    c = SimpleNamespace(cfg=cfg)
    sig = _chk_power(c, small, True)
    assert sig.passed and sig.severity == Severity.INFO and "moot" in sig.message
    inconclusive = _chk_power(c, small, False)
    assert not inconclusive.passed and inconclusive.severity == Severity.WARNING
    assert "inconclusive" in inconclusive.message and inconclusive.observed["required_n"] > 20


# --------------------------------------------------------------------------------------------
# Fairness
# --------------------------------------------------------------------------------------------


def test_group_report():
    recs = [{"id": str(i), "g": "a" if i < 10 else ("b" if i < 20 else "c")} for i in range(22)]
    correct = [1.0] * 10 + [0.0] * 5 + [1.0] * 5 + [1.0, 0.0]
    rep = group_report(recs, correct, "g", min_group_size=10)
    assert rep.accuracy == {"a": 1.0, "b": 0.5} and rep.excluded == ("c",)
    assert rep.disparity == 0.5 and rep.worst_group == "b" and rep.to_dict()["support"]["a"] == 10
    assert group_report(recs[:10], correct[:10], "g").disparity == 0.0
    with pytest.raises(KeyError, match="fairness field"):
        group_report([{"id": "x"}], [1.0], "g")
    with pytest.raises(ValueError, match="equal length"):
        group_report(recs, [1.0], "g")


def _fair_ctx(cfg, test, **gates):
    c2 = cfg.model_copy(update={"gates": cfg.gates.model_copy(update=gates)})
    return SimpleNamespace(cfg=c2, split=lambda name: test)


def test_fairness_gate(cfg):
    test = [{"id": str(i), "grp": "x" if i % 2 else "y"} for i in range(40)]
    even = SimpleNamespace(correct=tuple(1.0 for _ in range(40)))
    gap = SimpleNamespace(correct=tuple(1.0 if i % 2 else 0.5 for i in range(40)))
    off = _chk_fairness(_fair_ctx(cfg, test), SimpleNamespace(champ=even, cand=even))
    assert off.passed and off.severity == Severity.INFO
    on = _fair_ctx(cfg, test, fairness_field="grp")
    widened = _chk_fairness(on, SimpleNamespace(champ=even, cand=gap))
    assert not widened.passed and widened.observed["candidate_disparity"] == pytest.approx(0.5)
    narrowed = _chk_fairness(on, SimpleNamespace(champ=gap, cand=even))
    assert narrowed.passed
    too_small = _chk_fairness(
        _fair_ctx(cfg, test, fairness_field="grp", fairness_min_group_size=100),
        SimpleNamespace(champ=even, cand=even),
    )
    assert not too_small.passed and "fail-closed" in too_small.message


def test_fairness_gate_end_to_end(data_dir, key, tmp_path):
    cfg = make_cfg(
        data_dir,
        name="fair",
        adapt={"methods": ["lora"]},
        gates={"min_effect_size": 0.03, "max_shadow_p95_latency_ratio": 1.5, "fairness_field": "slice"},
    )
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.COMPLETED, res.blocked_by
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    fair = next(c for c in gate.body.checks if c.name == "fairness.group_disparity")
    assert fair.passed and fair.observed["candidate_disparity"] < fair.observed["champion_disparity"]


# --------------------------------------------------------------------------------------------
# Progressive canary ramp
# --------------------------------------------------------------------------------------------


def test_ramp_config_validation(data_dir):
    for ramp, match in [
        ([0.5, 0.25], "non-decreasing"),
        ([0.0, 0.5], r"\(0, 1\]"),
        ([0.05] * 11, "at most 10"),
    ]:
        with pytest.raises(ValidationError, match=match):
            MonitorConfig(ramp=ramp)
    with pytest.raises(ValidationError, match=r"routing\.canary_weight"):
        make_cfg(data_dir, monitor={"ramp": [0.1, 0.5]})


def test_drift_rule_is_bonferroni_over_windows():
    m = MonitorConfig(max_accuracy_drop=0.05, max_psi=0.2, alpha=0.03)
    w = {
        "accuracy_drop": 0.2,
        "accuracy_drop_p_value": 0.005,
        "confidence_psi": 0.0,
        "confidence_psi_p_value": 1.0,
        "oov_rate_increase": 0.0,
        "oov_rate_p_value": 1.0,
    }
    assert drift_alarms(w, m)["accuracy"]  # 0.005 < 0.03/3
    assert not drift_alarms(w, m, n_windows=3)["accuracy"]  # 0.005 > 0.03/9


def _ramp_cfg(data_dir, name):
    return make_cfg(
        data_dir,
        name=name,
        adapt={"methods": ["lora"]},
        monitor={"max_accuracy_drop": 0.08, "max_psi": 0.25, "ramp": [0.05, 0.25, 0.5]},
    )


def test_canary_ramp_completes_when_healthy(data_dir, key, tmp_path):
    with Engine(_ramp_cfg(data_dir, "ramp-ok"), tmp_path, auditor_key=key) as eng:
        res = eng.run()
    assert res.final_state == State.COMPLETED, res.blocked_by
    rep = eng.store.load(res.bindings["monitor:report"])
    assert [s["canary_weight"] for s in rep["steps"]] == [0.05, 0.25, 0.5]
    assert rep["halted_at"] is None and rep["final_canary_weight"] == 0.5
    # Sticky bucketing: the candidate share grows with the weight.
    shares = [s["arms"]["candidate"] / max(1, s["window"]) for s in rep["steps"]]
    assert shares[0] <= shares[-1]


def test_canary_ramp_halts_on_drift(data_dir, key, tmp_path):
    traffic = [
        {"id": f"s{j}", "input": " ".join(OOD[(j * 7 + k * 3) % 12] for k in range(10)), "label": "billing"}
        for j in range(180)
    ]
    with Engine(_ramp_cfg(data_dir, "ramp-drift"), tmp_path, auditor_key=key, monitor_traffic=traffic) as eng:
        res = eng.run()
    assert res.final_state == State.ROLLED_BACK and res.blocked_by == ["monitor.no_drift"]
    chk = next(c for c in res.verdicts[-1].body.checks if c.name == "monitor.no_drift")
    assert chk.message.startswith("drift at ramp step 0") and chk.observed["steps"] == 1


def test_monitor_gate_rejects_incomplete_ramp(data_dir):
    cfg = _ramp_cfg(data_dir, "ramp-unit")
    quiet = {
        "accuracy_drop": 0.0,
        "accuracy_drop_p_value": 1.0,
        "confidence_psi": 0.0,
        "confidence_psi_p_value": 1.0,
        "oov_rate_increase": 0.0,
        "oov_rate_p_value": 1.0,
    }
    for report, ok in [
        ({**quiet, "steps": [quiet] * 3, "halted_at": None}, True),
        ({**quiet, "steps": [quiet], "halted_at": None}, False),
    ]:
        c = SimpleNamespace(cfg=cfg, load=lambda role, r=report: r)
        res = chk_monitor(c)
        assert res.passed is ok
    assert "incomplete" in res.message


# --------------------------------------------------------------------------------------------
# Resilience
# --------------------------------------------------------------------------------------------


def _http_error(code, retry_after=None):
    h = Message()
    if retry_after is not None:
        h["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://x.test", code, "err", h, io.BytesIO(b""))


def test_retry_policy_and_primitives():
    rp = RetryPolicy(max_retries=3, backoff_s=0.5, max_backoff_s=4.0)
    assert [rp.delay(i) for i in range(5)] == [0.5, 1.0, 2.0, 4.0, 4.0]
    assert rp.delay(0, retry_after=3.0) == 3.0 and rp.delay(0, retry_after=60) == 4.0
    assert rp.retryable(_http_error(503)) and rp.retryable(_http_error(429))
    assert not rp.retryable(_http_error(400)) and not rp.retryable(ValueError("x"))
    assert rp.retryable(urllib.error.URLError("down")) and rp.retryable(TimeoutError())
    assert retry_after_seconds(_http_error(429, "2")) == 2.0
    assert retry_after_seconds(_http_error(429, "soon")) is None and retry_after_seconds(ValueError()) is None
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1)

    now = [0.0]
    waits: list[float] = []
    lim = RateLimiter(2.0, clock=lambda: now[0], sleep=waits.append)
    assert [lim.acquire() for _ in range(3)] == [0.0, 0.5, 1.0] and waits == [0.5, 1.0]
    with pytest.raises(ValueError):
        RateLimiter(0)

    br = CircuitBreaker(failure_threshold=2, cooldown_s=10, clock=lambda: now[0])
    br.record_failure()
    assert br.state == "closed" and br.allow()
    br.record_failure()
    assert br.state == "open" and not br.allow()
    now[0] = 20.0
    assert br.state == "half_open" and br.allow()
    br.record_failure()  # probe failed -> re-open
    assert br.state == "open"
    now[0] = 40.0
    br.record_success()
    assert br.state == "closed"
    with pytest.raises(ValueError):
        CircuitBreaker(failure_threshold=0)


def _ok_response():
    return {"choices": [{"message": {"content": "billing"}}], "usage": {"total_tokens": 7}}


def test_client_retries_transient_errors_only(cfg):
    spec = VariantSpec(base_model=cfg.base_model, labels=LABELS)
    calls: list[int] = []
    script = [_http_error(503), _http_error(429, "1"), _ok_response()]

    def transport(*a):
        calls.append(1)
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    slept: list[float] = []
    c = OpenAICompatibleClient(
        spec,
        base_url="https://x.test/v1",
        model="m",
        transport=transport,
        retry=RetryPolicy(max_retries=3, backoff_s=0.25),
        sleep=slept.append,
    )
    p = c.predict("refund please")
    assert p.error is None and p.label == "billing" and len(calls) == 3 and slept == [0.25, 1.0]
    assert c.retries_used == 2

    def bad_request(*a):
        raise _http_error(400)

    c2 = OpenAICompatibleClient(
        spec,
        base_url="https://x.test/v1",
        model="m",
        transport=bad_request,
        retry=RetryPolicy(max_retries=3),
        sleep=slept.append,
    )
    assert c2.predict("x").error.startswith("HTTPError") and c2.retries_used == 0

    def down(*a):
        raise urllib.error.URLError("refused")

    c3 = OpenAICompatibleClient(
        spec,
        base_url="https://x.test/v1",
        model="m",
        transport=down,
        retry=RetryPolicy(max_retries=2, backoff_s=0.0),
        sleep=lambda s: None,
    )
    assert c3.predict("x").error.startswith("URLError") and c3.retries_used == 2


def test_circuit_breaker_fails_fast_as_error_predictions(cfg):
    spec = VariantSpec(base_model=cfg.base_model, labels=LABELS)
    calls: list[int] = []

    def down(*a):
        calls.append(1)
        raise urllib.error.URLError("refused")

    br = CircuitBreaker(failure_threshold=2, cooldown_s=3600)
    make = openai_compatible_factory(
        base_url="https://x.test/v1", model="m", transport=down, breaker=br, rate_limit_rps=1000.0
    )
    a, b = make(spec), make(spec)
    assert a.rate_limiter is b.rate_limiter is not None and a.breaker is b.breaker is br
    a.predict("x")
    b.predict("y")
    p = a.predict("z")
    assert p.error.startswith("CircuitOpen") and len(calls) == 2


# --------------------------------------------------------------------------------------------
# Cascade
# --------------------------------------------------------------------------------------------


def test_cascade_optimizer():
    conf = [0.95, 0.9, 0.85, 0.4, 0.3, 0.2]
    cheap_ok = [1, 1, 1, 0, 0, 1]
    strong_ok = [1, 1, 1, 1, 1, 1]
    plan = optimize_cascade(
        conf, cheap_ok, strong_ok, cheap_cost=1.0, strong_cost=10.0, max_accuracy_loss=0.0
    )
    assert plan.chosen is not None and plan.chosen.accuracy == 1.0
    assert plan.chosen.threshold == 0.85 and plan.chosen.escalation_rate == pytest.approx(0.5)
    assert plan.savings == pytest.approx(1 - 6.0 / 10.0)
    loose = optimize_cascade(
        conf, cheap_ok, strong_ok, cheap_cost=1.0, strong_cost=10.0, max_accuracy_loss=0.4
    )
    assert loose.chosen.threshold == 0.0 and loose.chosen.mean_cost_usd == 1.0
    accs = [p.accuracy for p in plan.frontier]
    assert accs == sorted(accs) and plan.to_dict()["strong_only"]["threshold"] is None
    # When cascading cannot beat the strong model's cost, no cascade is recommended.
    pricey = optimize_cascade(conf, cheap_ok, strong_ok, cheap_cost=10.0, strong_cost=1.0)
    assert pricey.chosen is None and pricey.savings == 0.0
    with pytest.raises(ValueError, match="at least one"):
        optimize_cascade([], [], [], cheap_cost=1.0, strong_cost=1.0)
    with pytest.raises(ValueError, match="same length"):
        optimize_cascade([0.5], [1], [1, 0], cheap_cost=1.0, strong_cost=1.0)
    with pytest.raises(ValueError, match="max_accuracy_loss"):
        optimize_cascade([0.5], [1], [1], cheap_cost=1.0, strong_cost=1.0, max_accuracy_loss=2)


# --------------------------------------------------------------------------------------------
# Evidence bundles
# --------------------------------------------------------------------------------------------


def test_bundle_roundtrip_is_deterministic_and_verifiable(completed_run, key, tmp_path, capsys):
    eng, res = completed_run
    d1 = export_bundle(eng.workdir, tmp_path / "a.tgz")
    d2 = export_bundle(eng.workdir, tmp_path / "b.tgz")
    assert d1 == d2 and (tmp_path / "a.tgz").read_bytes() == (tmp_path / "b.tgz").read_bytes()
    out = import_bundle(tmp_path / "a.tgz", tmp_path / "x")
    rep = verify_run_dir(out, key.verifying_key)
    assert rep.ok and rep.head_hash == res.head_hash
    assert main(["verify", str(tmp_path / "a.tgz"), "--pubkey", key.verifying_key.to_bytes().hex()]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["bundle", str(eng.workdir), "--out", str(tmp_path / "c.tgz")]) == 0
    assert json.loads(capsys.readouterr().out)["sha256"] == d1


def _rewrite(src, dst, mutate):
    with tarfile.open(src, "r:gz") as t:
        entries = [(m, t.extractfile(m).read()) for m in t.getmembers()]
    entries = mutate(entries)
    with tarfile.open(dst, "w:gz") as t:
        for m, data in entries:
            if data is None:
                t.addfile(m)
            else:
                m.size = len(data)
                t.addfile(m, io.BytesIO(data))


def test_bundle_rejects_tampering_and_unsafe_entries(completed_run, tmp_path):
    eng, _ = completed_run
    src = tmp_path / "ok.tgz"
    export_bundle(eng.workdir, src)

    def flip(entries):
        return [(m, b"x" + d if m.name == "transitions.jsonl" else d) for m, d in entries]

    def drop_manifest(entries):
        return [(m, d) for m, d in entries if m.name != MANIFEST]

    def extra(entries):
        return [*entries, (tarfile.TarInfo("artifacts/objects/extra"), b"zz")]

    def evil(entries):
        return [*entries, (tarfile.TarInfo("../evil"), b"pwn")]

    def stray(entries):
        return [*entries, (tarfile.TarInfo("notes.txt"), b"hi")]

    def link(entries):
        info = tarfile.TarInfo("verdicts/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        return [*entries, (info, None)]

    def dup(entries):
        return [*entries, entries[-1]]

    for i, (mutate, match) in enumerate(
        [
            (flip, "does not match its manifest digest"),
            (drop_manifest, "no manifest"),
            (extra, "do not match its manifest"),
            (evil, "unsafe path"),
            (stray, "unexpected path"),
            (link, "not a regular file"),
            (dup, "duplicate"),
        ]
    ):
        bad = tmp_path / f"bad{i}.tgz"
        _rewrite(src, bad, mutate)
        with pytest.raises(IntegrityError, match=match):
            import_bundle(bad, tmp_path / f"out{i}")
    assert not (tmp_path / "evil").exists()
    with pytest.raises(IntegrityError, match="missing"):
        export_bundle(tmp_path, tmp_path / "nope.tgz")


# --------------------------------------------------------------------------------------------
# Ops: plan, status, diff, metrics, cycle, power, cascade
# --------------------------------------------------------------------------------------------


def test_plan_summary_lints_config(cfg, tmp_path, capsys):
    s = plan_summary(cfg)
    assert s["run_id"] == cfg.run_id and s["path"][0] == "INGEST" and s["path"][-1] == "COMPLETED"
    assert s["audited_gates"] == len(s["path"]) - 1 and not s["problems"]
    assert s["budget_totals"]["max_cost_usd"] > 0
    bad = cfg.model_copy(
        update={
            "gates": cfg.gates.model_copy(update={"custom_checks": ("acme.nope",)}),
            "governance": cfg.governance.model_copy(update={"approvers": ("ab" * 32,)}),
        }
    )
    probs = plan_summary(bad)["problems"]
    assert any("acme.nope" in p for p in probs) and any("quorum is 0" in p for p in probs)
    (tmp_path / "ok.json").write_text(cfg.model_dump_json())
    (tmp_path / "bad.json").write_text(bad.model_dump_json())
    assert main(["plan", "--config", str(tmp_path / "ok.json")]) == 0
    assert main(["plan", "--config", str(tmp_path / "bad.json")]) == 1
    capsys.readouterr()


def test_status_diff_metrics(completed_run, data_dir, key, tmp_path, capsys):
    eng, _ = completed_run
    st = run_status(eng.workdir)
    assert (
        st["state"] == "COMPLETED"
        and st["terminal"]
        and not st["awaiting_approval"]
        and st["blocked_by"] == []
    )
    strict = make_cfg(data_dir, name="strict-ops", gates={"min_effect_size": 0.99})
    with Engine(strict, tmp_path, auditor_key=key) as e2:
        e2.run()
    st2 = run_status(e2.workdir)
    assert st2["state"] == "ROLLED_BACK" and "promotion.min_effect_size" in st2["blocked_by"]
    diff = diff_runs(eng.workdir, e2.workdir)
    assert "gates.min_effect_size" in diff["config"] and "name" in diff["config"]
    assert diff["a"]["final_state"] == "COMPLETED" and diff["b"]["final_state"] == "ROLLED_BACK"
    assert diff["candidate_accuracy_delta"] == pytest.approx(0.0)
    text = prometheus_metrics(eng.workdir)
    assert "# TYPE openspecializer_run_state gauge" in text and 'state="COMPLETED"} 1' in text
    assert 'check="promotion.significance"' in text and "openspecializer_stage_cost_usd{" in text
    for args in (["status", str(eng.workdir)], ["diff", str(eng.workdir), str(e2.workdir)]):
        assert main(args) == 0
        json.loads(capsys.readouterr().out)
    assert main(["metrics", str(eng.workdir)]) == 0
    assert capsys.readouterr().out == text
    assert main(["metrics", str(eng.workdir), "--out", str(tmp_path / "m.prom")]) == 0
    assert (tmp_path / "m.prom").read_text() == text
    assert main(["cascade", str(eng.workdir), "--cheap", "candidate"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["strong_only"]["threshold"] is None and "frontier" in out
    assert main(["power", "--effect", "0.05", "--discordance", "0.2", "--n", "300"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["required_n"] > 300 and 0 < out["power_at_n"] < 0.8


def test_status_of_paused_run(data_dir, key, tmp_path):
    from openspecializer.core.signing import SigningKey

    approver = SigningKey.from_seed(b"\x0d" * 32)
    cfg = make_cfg(
        data_dir,
        name="paused-status",
        adapt={"methods": ["lora"]},
        governance={"approvers": [approver.verifying_key.to_bytes().hex()], "quorum": 1},
    )
    with Engine(cfg, tmp_path, auditor_key=key) as eng:
        eng.run()
    st = run_status(eng.workdir)
    assert st["awaiting_approval"] and st["approval_request"]["quorum"] == 1 and not st["terminal"]


def test_cycle_registers_then_holds_champion(cfg, key, tmp_path, capsys):
    (tmp_path / "k.pem").write_bytes(key.to_pem())
    reg = str(tmp_path / "reg.jsonl")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(cfg.model_copy(update={"name": "cycle"}).model_dump_json())
    args = [
        "cycle",
        "--config",
        str(cfg_path),
        "--registry",
        reg,
        "--workdir",
        str(tmp_path / "r1"),
        "--key",
        str(tmp_path / "k.pem"),
    ]
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["registered"]["seq"] == 0 and first["previous_champion"] is None
    # Next cycle (new seed) specialises against the registered champion; it cannot beat it
    # significantly, so it rolls back and the registry keeps the champion.
    cfg_path.write_text(cfg.model_copy(update={"name": "cycle", "seed": 99}).model_dump_json())
    args[args.index(str(tmp_path / "r1"))] = str(tmp_path / "r2")
    assert main(args) == 2
    second = json.loads(capsys.readouterr().out)
    assert second["previous_champion"] == first["registered"]["variant_id"] and second["registered"] is None
