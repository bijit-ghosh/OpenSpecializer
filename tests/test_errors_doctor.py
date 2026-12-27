"""User-facing errors are one actionable line (never a traceback), and `doctor` diagnoses the
environment. Covers config/YAML/key/run-dir errors, the CLI safety net and plan pre-flight."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from openspecializer import doctor as doc
from openspecializer.cli import main
from openspecializer.core.config import load_config, read_run_config
from openspecializer.core.errors import ConfigError, IntegrityError
from openspecializer.core.signing import SigningKey, VerifyingKey
from openspecializer.ops import plan_summary
from openspecializer.verify import parse_keys

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "configs" / "support_triage.yaml"


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


# --------------------------------------------------------------------------------------------
# Config errors
# --------------------------------------------------------------------------------------------


def test_yaml_and_json_syntax_errors_name_the_location(tmp_path):
    with pytest.raises(ConfigError, match=r"invalid YAML in .*bad\.yaml: line 3, column 1"):
        load_config(_write(tmp_path, "bad.yaml", "name: x\nseed: [unclosed\n"))
    with pytest.raises(ConfigError, match=r"invalid JSON in .*bad\.json: line 1, column 2"):
        load_config(_write(tmp_path, "bad.json", "{oops}"))
    with pytest.raises(ConfigError, match="root must be a mapping, got list"):
        load_config(_write(tmp_path, "list.yaml", "- 1\n- 2\n"))


def test_validation_errors_are_listed_with_did_you_mean(tmp_path):
    text = SHIPPED.read_text().replace("\nseed:", "\nseeed:").replace("  alpha:", "  alpah:")
    with pytest.raises(ConfigError) as ei:
        load_config(_write(tmp_path, "typo.yaml", text))
    msg = str(ei.value)
    assert "  - seeed: unknown field; did you mean 'seed'?" in msg
    assert "  - gates.alpah: unknown field; did you mean 'alpha'?" in msg
    assert "  - seed: Field required" in msg
    assert "pydantic.dev" not in msg  # no library boilerplate
    rng = SHIPPED.read_text().replace("  alpha: 0.05", "  alpha: 7")
    with pytest.raises(ConfigError, match=r"gates\.alpha: Input should be less than 0\.5 \(got 7\)"):
        load_config(_write(tmp_path, "range.yaml", rng))
    far = SHIPPED.read_text().replace("\nseed:", "\nzzzzzzzz:")
    with pytest.raises(ConfigError, match=r"zzzzzzzz: unknown field$"):
        load_config(_write(tmp_path, "far.yaml", far))


def test_validation_long_inputs_are_truncated(tmp_path):
    text = SHIPPED.read_text().replace("tenant: acme", "tenant: [" + ", ".join(["1"] * 80) + "]")
    with pytest.raises(ConfigError, match=r"tenant: .*\.\.\.\)"):
        load_config(_write(tmp_path, "long.yaml", text))


def test_read_run_config_errors(tmp_path, completed_run):
    with pytest.raises(ConfigError, match="is not a directory"):
        read_run_config(tmp_path / "nope")
    with pytest.raises(ConfigError, match=r"no config\.json"):
        read_run_config(tmp_path)
    (tmp_path / "config.json").write_text("{not json")
    with pytest.raises(IntegrityError, match="corrupt or from an incompatible version"):
        read_run_config(tmp_path)
    eng, _ = completed_run
    assert read_run_config(eng.workdir).run_id == eng.cfg.run_id


# --------------------------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------------------------


def test_key_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="cannot read key file"):
        SigningKey.from_pem_file(tmp_path / "missing.pem")
    with pytest.raises(ConfigError, match="not a valid PEM private key"):
        SigningKey.from_pem_file(_write(tmp_path, "bad.pem", "garbage"))
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    enc = Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(b"pw"),
    )
    (tmp_path / "enc.pem").write_bytes(enc)
    with pytest.raises(ConfigError, match="encrypted private keys are not supported"):
        SigningKey.from_pem_file(tmp_path / "enc.pem")


def test_public_key_parsing_errors():
    with pytest.raises(ConfigError, match="not hex"):
        parse_keys("zz")
    with pytest.raises(ConfigError, match=r"expected 32 bytes .* got 1"):
        parse_keys("00")
    with pytest.raises(ConfigError, match="expected 32 bytes"):
        VerifyingKey.from_bytes(b"\x00" * 31)
    k = SigningKey.from_seed(b"\x03" * 32).verifying_key
    assert parse_keys(f" {k.to_bytes().hex()} ,")[0].key_id == k.key_id


# --------------------------------------------------------------------------------------------
# CLI safety net
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        (["status", "nodir"], "error: ConfigError: nodir is not a directory"),
        (["explain", "."], "is not an OpenSpecializer run directory"),
        (["verify", ".", "--pubkey", "zz"], "invalid public key"),
        (
            ["power", "--effect", "2"],
            "error: ValueError: effect must lie in (0, 1) (set OPENSPECIALIZER_DEBUG=1",
        ),
        (["run", "--config", "missing.yaml", "--ephemeral-key"], "cannot read config"),
    ],
)
def test_cli_errors_are_one_line(argv, needle, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENSPECIALIZER_DEBUG", raising=False)
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert needle in err and "Traceback" not in err


def test_cli_file_not_found_and_debug_and_interrupt(tmp_path, monkeypatch, capsys):
    import openspecializer.cli as cli

    monkeypatch.setattr(cli, "cmd_status", _raises(FileNotFoundError(2, "No such file", "/x/y.json")))
    monkeypatch.delenv("OPENSPECIALIZER_DEBUG", raising=False)
    assert main(["status", "r"]) == 1
    assert "error: file not found: /x/y.json" in capsys.readouterr().err
    monkeypatch.setenv("OPENSPECIALIZER_DEBUG", "1")
    with pytest.raises(FileNotFoundError):
        main(["status", "r"])
    monkeypatch.setattr(cli, "cmd_status", _raises(ConfigError("x")))
    with pytest.raises(ConfigError):  # debug mode re-raises engine errors too
        main(["status", "r"])
    monkeypatch.setenv("OPENSPECIALIZER_DEBUG", "0")

    monkeypatch.setattr(cli, "cmd_status", _raises(KeyboardInterrupt()))
    assert main(["status", "r"]) == 130
    assert "interrupted" in capsys.readouterr().err


def _raises(exc):
    def fn(*_args, **_kwargs):
        raise exc

    return fn


# --------------------------------------------------------------------------------------------
# plan pre-flight
# --------------------------------------------------------------------------------------------


def test_plan_preflights_data_files(cfg, tmp_path):
    ok = plan_summary(cfg, base_dir=tmp_path)
    assert ok["problems"] == [] and ok["data"]["dataset"]["records"] > 0
    assert ok["data"]["dataset"]["sha256"].startswith("sha256:")
    missing = cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update={"path": "nope.jsonl"})})
    assert any("dataset file not found" in p for p in plan_summary(missing, base_dir=tmp_path)["problems"])
    bad = _write(tmp_path, "bad.jsonl", "{broken\n")
    empty = _write(tmp_path, "empty.jsonl", "\n")
    for path, needle in ((bad, "malformed"), (empty, "empty")):
        c2 = cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update={"must_pass_path": str(path)})})
        assert any(needle in p for p in plan_summary(c2, base_dir=tmp_path)["problems"])
    pinned = cfg.model_copy(
        update={"dataset": cfg.dataset.model_copy(update={"expected_sha256": "sha256:" + "0" * 64})}
    )
    assert any("ingest gate would BLOCK" in p for p in plan_summary(pinned, base_dir=tmp_path)["problems"])


def test_plan_cli_exits_1_on_missing_data(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["plan", "--config", str(SHIPPED)]) == 1
    assert any("dataset file not found" in p for p in json.loads(capsys.readouterr().out)["problems"])
    assert main(["synth", "--out", "examples/data"]) == 0
    capsys.readouterr()
    assert main(["plan", "--config", str(SHIPPED), "--base-dir", str(tmp_path)]) == 0


# --------------------------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------------------------


def _by_check(report):
    return {f["check"]: f for f in report["findings"]}


@pytest.fixture
def keyfile(tmp_path):
    p = tmp_path / "auditor.pem"
    p.write_bytes(SigningKey.from_seed(b"\x04" * 32).to_pem())
    p.chmod(0o600)
    return p


def test_doctor_healthy(keyfile, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["synth", "--out", "examples/data"]) == 0
    monkeypatch.setenv("MY_LLM_KEY", "sk-secret-value")
    rep = doc.run_doctor(
        key_path=str(keyfile),
        config=str(SHIPPED),
        workdir=str(tmp_path / "runs"),
        api_key_envs=["MY_LLM_KEY"],
    )
    f = _by_check(rep)
    assert rep["healthy"], [x for x in rep["findings"] if x["status"] == "FAIL"]
    assert (
        f["crypto"]["status"] == "OK" and f["auditor_key_permissions"]["detail"] == "mode 0600 (owner only)"
    )
    assert f["config_preflight"]["status"] == "OK"
    assert f["dataset_pinned"]["status"] == "WARN" and "sha256:" in f["dataset_pinned"]["fix"]
    assert f["credential:MY_LLM_KEY"]["status"] == "OK"
    assert "sk-secret-value" not in json.dumps(rep)  # secrets are never shown
    capsys.readouterr()
    args = ["doctor", "--key", str(keyfile), "--workdir", str(tmp_path / "runs"), "--json"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["healthy"]
    assert main(args[:-1]) == 0
    assert "-> healthy" in capsys.readouterr().out


def test_doctor_failures(keyfile, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENSPECIALIZER_AUDITOR_KEY_PATH", raising=False)
    f = _by_check(doc.run_doctor(workdir=str(tmp_path)))
    assert f["auditor_key"]["status"] == "FAIL" and "fail-closed" in f["auditor_key"]["detail"]
    bad = _write(tmp_path, "bad.pem", "nope")
    assert (
        _by_check(doc.run_doctor(key_path=str(bad), workdir=str(tmp_path)))["auditor_key"]["status"] == "FAIL"
    )
    if os.name == "posix":
        keyfile.chmod(0o644)
        perm = _by_check(doc.run_doctor(key_path=str(keyfile), workdir=str(tmp_path)))[
            "auditor_key_permissions"
        ]
        assert perm["status"] == "FAIL" and perm["fix"] == f"chmod 600 {keyfile}"
    rep = doc.run_doctor(key_path=None, workdir=str(tmp_path), api_key_envs=["SURELY_UNSET_KEY_X"])
    assert _by_check(rep)["credential:SURELY_UNSET_KEY_X"]["status"] == "FAIL" and not rep["healthy"]
    bad_cfg = _write(tmp_path, "c.yaml", "name: [x\n")
    assert _by_check(doc.run_doctor(config=str(bad_cfg), workdir=str(tmp_path)))["config"]["status"] == "FAIL"
    pre = _by_check(
        doc.run_doctor(config=str(SHIPPED), workdir=str(tmp_path), base_dir=str(tmp_path / "empty"))
    )
    assert pre["config_preflight"]["status"] == "FAIL"
    text = doc.render(rep)
    assert "fix: export SURELY_UNSET_KEY_X=..." in text and "NOT healthy" in text
    assert main(["doctor", "--workdir", str(tmp_path)]) == 1
    capsys.readouterr()


def test_doctor_workdir_and_disk(tmp_path, monkeypatch):
    ro = tmp_path / "ro"
    ro.mkdir()
    monkeypatch.setattr(doc.tempfile, "NamedTemporaryFile", _raises(PermissionError(13, "Permission denied")))
    w = _by_check(doc.run_doctor(workdir=str(ro)))["workdir"]
    assert w["status"] == "FAIL" and "not writable (Permission denied)" in w["detail"]
    monkeypatch.undo()
    monkeypatch.setattr(doc.shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(10, 9, 1))
    d = _by_check(doc.run_doctor(workdir=str(tmp_path / "new" / "runs")))
    assert d["disk_space"]["status"] == "WARN" and "will be created" in d["workdir"]["detail"]


def test_doctor_python_and_crypto_failures(monkeypatch):
    monkeypatch.setattr(doc, "MIN_PYTHON", (99, 0))
    assert doc._python().status == "FAIL"
    monkeypatch.setattr(doc.importlib, "import_module", _fail_optional)
    deps = {f.check: f for f in doc._dependencies()}
    assert deps["optional:torch"].detail.startswith("not installed")

    class Forgiving:
        def __init__(self):
            self.real = SigningKey.from_seed(b"\x05" * 32)
            self.key_id = self.real.key_id
            self.verifying_key = self

        def sign(self, msg):
            return self.real.sign(msg)

        def verify(self, *a):
            return None  # accepts anything: a broken backend

    monkeypatch.setattr(SigningKey, "generate_ephemeral", staticmethod(Forgiving))
    assert doc._crypto_selftest().status == "FAIL"


def _fail_optional(name):
    import importlib

    if name in doc.OPTIONAL_DEPS:
        raise ImportError(name)
    return importlib.__import__(name)
