import json
from pathlib import Path

import pytest

from openspecializer.cli import main
from openspecializer.core.schemas import EventKind
from openspecializer.core.states import State
from openspecializer.telemetry import (
    JsonlSink,
    MemorySink,
    OTelSink,
    Telemetry,
    collect_resource_metrics,
    summarize_distribution,
)


def _tel(sinks):
    return Telemetry(run_id="r", tenant="t", domain="d", sinks=sinks, clock_ns=lambda: 42)


def test_telemetry_requires_sink_and_is_deterministic(tmp_path):
    with pytest.raises(ValueError):
        _tel([])
    a, b = MemorySink(), MemorySink()
    for s in (a, b):
        t = _tel([s])
        t.emit(EventKind.TRANSITION, "x", state=State.INGEST, metrics={"m": 1})
        t.emit(EventKind.EVAL, "y", artifact_version="v", attributes={"k": "v"})
    assert a.events == b.events
    assert a.events[0].span_id != a.events[1].span_id


def test_jsonl_sink_roundtrip(tmp_path):
    sink = JsonlSink(tmp_path / "t" / "e.jsonl")
    assert sink.read() == []
    _tel([sink]).emit(EventKind.DRIFT, "d", metrics={"psi": 0.1})
    assert sink.read()[0].metrics == {"psi": 0.1}


def test_otel_sink_with_sdk():
    trace = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = trace.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    from opentelemetry import trace as api

    api.set_tracer_provider(provider)
    sink = OTelSink()
    _tel([sink]).emit(
        EventKind.EVAL,
        "eval",
        state=State.GATE_REVIEW,
        artifact_version="v",
        attributes={"a": 1, "skip": [1]},
        metrics={"acc": 0.9},
    )
    spans = exporter.get_finished_spans()
    assert spans and spans[0].attributes["openspecializer.run_id"] == "r"
    assert "openspecializer.attr.skip" not in spans[0].attributes


def test_otel_sink_api_only_noop():
    sink = OTelSink()  # no SDK configured: API no-op provider, must not raise
    _tel([sink]).emit(EventKind.EVAL, "e", metrics={"x": 1.0})


def test_distribution_and_resources():
    assert summarize_distribution([]) == {"count": 0.0}
    s = summarize_distribution([1, 2, 3, 4])
    assert s["p50"] == 2.5 and s["max"] == 4
    assert collect_resource_metrics()["max_rss_mb"] > 0


def test_cli_end_to_end(tmp_path, capsys, monkeypatch):
    assert main(["synth", "--out", str(tmp_path / "data"), "--n", "600"]) == 0
    capsys.readouterr()
    assert main(["keygen", "--out", str(tmp_path / "k.pem")]) == 0
    key = json.loads(capsys.readouterr().out)
    assert (tmp_path / "k.pem").stat().st_mode & 0o777 == 0o600
    cfg = tmp_path / "c.yaml"
    text = Path("configs/support_triage.yaml").read_text().replace("examples/data", str(tmp_path / "data"))
    cfg.write_text(text)
    rc = main(
        ["run", "--config", str(cfg), "--workdir", str(tmp_path / "runs"), "--key", str(tmp_path / "k.pem")]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["final_state"] == "COMPLETED", out
    assert main(["verify", out["run_dir"], "--pubkey", key["public_key_hex"]]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["replay", out["run_dir"], "--ephemeral-key"]) == 0
    assert json.loads(capsys.readouterr().out)["reproducible"]
    monkeypatch.delenv("OPENSPECIALIZER_AUDITOR_KEY_PATH", raising=False)
    assert (
        main(["run", "--config", str(cfg), "--workdir", str(tmp_path / "runs2")]) == 1
    )  # no key: fail-closed
    assert "fail-closed" in capsys.readouterr().err


def test_cli_rollback_exit_code(tmp_path, capsys):
    main(["synth", "--out", str(tmp_path / "data")])
    cfg = tmp_path / "c.yaml"
    text = Path("configs/support_triage.yaml").read_text().replace("examples/data", str(tmp_path / "data"))
    cfg.write_text(text.replace("min_effect_size: 0.03", "min_effect_size: 0.99"))
    capsys.readouterr()
    assert main(["run", "--config", str(cfg), "--workdir", str(tmp_path / "r"), "--ephemeral-key"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["blocked_by"] == ["promotion.min_effect_size"]


def test_cli_readiness(capsys, monkeypatch):
    import functools

    from openspecializer import readiness

    fast = (
        *readiness.CHECKS[:4],
        functools.partial(readiness.check_false_rollback_rate, seeds=2),
        functools.partial(readiness.check_drift_detection, seeds=1),
        readiness.check_adversarial_gate,
        readiness.check_human_approval,
        readiness.check_canary_ramp,
        readiness.check_evidence_bundle,
    )
    monkeypatch.setattr(readiness, "CHECKS", fast)
    assert main(["readiness", "--json"]) == 0
    assert all(o["passed"] for o in json.loads(capsys.readouterr().out))
