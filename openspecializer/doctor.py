"""``openspecializer doctor``: diagnose the installation and environment before a run.

Each check reports OK, WARN or FAIL with a concrete fix. FAIL means a run would fail (or would
run less safely than configured); the command then exits non-zero, so it can gate a deploy.
Nothing here contacts the network or prints secret values.
"""

from __future__ import annotations

import importlib
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openspecializer import __version__
from openspecializer.core.errors import IntegrityError, OpenSpecializerError

OK, WARN, FAIL = "OK", "WARN", "FAIL"
MIN_PYTHON = (3, 11)
CORE_DEPS = ("numpy", "pydantic", "cryptography", "yaml")
OPTIONAL_DEPS = {
    "opentelemetry": "otel extra: OpenTelemetry export (`pip install openspecializer[otel]`)",
    "torch": "hf extra: real LoRA/DPO training (`pip install openspecializer[hf]`)",
    "peft": "hf extra: LoRA adapters",
    "trl": "hf extra: DPO trainer",
}
MIN_FREE_BYTES = 1 << 30


@dataclass(frozen=True)
class Finding:
    check: str
    status: str
    detail: str
    fix: str = ""


def _python() -> Finding:
    v = sys.version_info
    ok = (v.major, v.minor) >= MIN_PYTHON
    return Finding(
        "python",
        OK if ok else FAIL,
        f"Python {v.major}.{v.minor}.{v.micro}",
        "" if ok else f"use Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
    )


def _dependencies() -> list[Finding]:
    out = []
    for mod in CORE_DEPS:
        try:
            m = importlib.import_module(mod)
            out.append(Finding(f"dependency:{mod}", OK, str(getattr(m, "__version__", "installed"))))
        except ImportError as exc:  # pragma: no cover - the package cannot import without them
            out.append(Finding(f"dependency:{mod}", FAIL, str(exc), "reinstall: pip install openspecializer"))
    for mod, what in OPTIONAL_DEPS.items():
        try:
            importlib.import_module(mod)
            out.append(Finding(f"optional:{mod}", OK, "installed"))
        except ImportError:
            out.append(Finding(f"optional:{mod}", OK, f"not installed ({what})"))
    return out


def _crypto_selftest() -> Finding:
    from openspecializer.core.signing import SigningKey

    k = SigningKey.generate_ephemeral()
    msg = b"openspecializer doctor"
    sig = k.sign(msg)
    k.verifying_key.verify(msg, sig, k.key_id)
    try:
        k.verifying_key.verify(msg + b"!", sig, k.key_id)
    except IntegrityError:
        return Finding("crypto", OK, "Ed25519 sign/verify and tamper detection work")
    return Finding(
        "crypto", FAIL, "a tampered message verified", "the cryptography backend is broken; reinstall it"
    )


def _auditor_key(key_path: str | None) -> list[Finding]:
    from openspecializer.core.signing import KEY_ENV, SigningKey

    path = key_path or os.environ.get(KEY_ENV)
    if not path:
        return [
            Finding(
                "auditor_key",
                FAIL,
                f"no key given and {KEY_ENV} is not set (runs refuse to start: fail-closed)",
                f"openspecializer keygen --out auditor.pem && export {KEY_ENV}=$PWD/auditor.pem",
            )
        ]
    p = Path(path)
    try:
        key = SigningKey.from_pem_file(p)
    except OpenSpecializerError as exc:
        return [Finding("auditor_key", FAIL, str(exc), "point --key / the env var at a key made by `keygen`")]
    out = [
        Finding(
            "auditor_key",
            OK,
            f"{p} loads; key_id {key.key_id}, public key {key.verifying_key.to_bytes().hex()}",
        )
    ]
    if os.name == "posix":
        mode = stat.S_IMODE(p.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            out.append(
                Finding(
                    "auditor_key_permissions",
                    FAIL,
                    f"{p} is accessible by group/others (mode {mode:04o}); anyone who can read it can forge verdicts",
                    f"chmod 600 {p}",
                )
            )
        else:
            out.append(Finding("auditor_key_permissions", OK, f"mode {mode:04o} (owner only)"))
    return out


def _workdir(workdir: str) -> list[Finding]:
    d = Path(workdir)
    probe = d if d.exists() else next((p for p in d.absolute().parents if p.exists()), Path("/"))
    try:
        target = d if d.exists() else probe
        with tempfile.NamedTemporaryFile(dir=target, prefix=".doctor-", delete=True) as fh:
            fh.write(b"ok")
            fh.flush()
    except OSError as exc:
        return [
            Finding(
                "workdir", FAIL, f"{d}: not writable ({exc.strerror or exc})", "choose a writable --workdir"
            )
        ]
    out = [
        Finding("workdir", OK, f"{d.absolute()} is writable" + ("" if d.exists() else " (will be created)"))
    ]
    free = shutil.disk_usage(probe).free
    out.append(
        Finding(
            "disk_space",
            OK if free >= MIN_FREE_BYTES else WARN,
            f"{free / (1 << 30):.1f} GiB free",
            "" if free >= MIN_FREE_BYTES else "artifacts are write-once; free space or move --workdir",
        )
    )
    return out


def _config(config: str, base_dir: str) -> list[Finding]:
    from openspecializer.core.config import load_config
    from openspecializer.ops import plan_summary

    try:
        cfg = load_config(config)
    except OpenSpecializerError as exc:
        return [Finding("config", FAIL, str(exc), "fix the listed fields; `openspecializer plan` re-checks")]
    out = [Finding("config", OK, f"{config} is valid; run_id {cfg.run_id}")]
    summary = plan_summary(cfg, base_dir=base_dir)
    for problem in summary["problems"]:
        out.append(Finding("config_preflight", FAIL, problem, "see `openspecializer plan --config ...`"))
    if not summary["problems"]:
        n = summary["data"].get("dataset", {}).get("records", 0)
        out.append(Finding("config_preflight", OK, f"data files present ({n} records); policy checks known"))
    if cfg.dataset.expected_sha256 is None:
        out.append(
            Finding(
                "dataset_pinned",
                WARN,
                "dataset.expected_sha256 is not pinned (the ingest gate only warns)",
                f"pin dataset.expected_sha256: {summary['data'].get('dataset', {}).get('sha256', '<run plan>')}",
            )
        )
    return out


def _credentials(env_vars: list[str]) -> list[Finding]:
    out = []
    for name in env_vars:
        present = bool(os.environ.get(name))
        out.append(
            Finding(
                f"credential:{name}",
                OK if present else FAIL,
                "set (value not shown)" if present else "not set; remote calls will return errors",
                "" if present else f"export {name}=... (never put keys in the config)",
            )
        )
    return out


def run_doctor(
    *,
    key_path: str | None = None,
    config: str | None = None,
    base_dir: str = ".",
    workdir: str = "runs",
    api_key_envs: list[str] | None = None,
) -> dict[str, Any]:
    steps: list[Callable[[], Finding | list[Finding]]] = [
        _python,
        _dependencies,
        _crypto_selftest,
        lambda: _auditor_key(key_path),
        lambda: _workdir(workdir),
    ]
    if config:
        steps.append(lambda: _config(config, base_dir))
    if api_key_envs:
        steps.append(lambda: _credentials(api_key_envs))
    findings: list[Finding] = [Finding("version", OK, f"openspecializer {__version__}")]
    for step in steps:
        res = step()
        findings += res if isinstance(res, list) else [res]
    counts = {s: sum(f.status == s for f in findings) for s in (OK, WARN, FAIL)}
    return {"healthy": counts[FAIL] == 0, "counts": counts, "findings": [asdict(f) for f in findings]}


def render(report: dict[str, Any]) -> str:
    lines = []
    for f in report["findings"]:
        lines.append(f"[{f['status']:<4}] {f['check']:<26} {f['detail']}")
        if f["fix"] and f["status"] != OK:
            lines.append(f"       {'':<26} fix: {f['fix']}")
    c = report["counts"]
    verdict = "healthy" if report["healthy"] else "NOT healthy"
    lines.append(f"\ndoctor: {c[OK]} ok, {c[WARN]} warning(s), {c[FAIL]} failure(s) -> {verdict}")
    return "\n".join(lines)
