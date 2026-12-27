"""Offline verification of a run directory: hash chain, verdict signatures, artifact integrity,
and bit-for-bit reproducibility by replay."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.config import read_run_config
from openspecializer.core.errors import ConfigError, IntegrityError
from openspecializer.core.schemas import SignedVerdict
from openspecializer.core.signing import SigningKey, VerifyingKey
from openspecializer.core.state_machine import StateMachine


@dataclass
class VerifyReport:
    run_id: str
    transitions: int
    final_state: str
    head_hash: str
    verdicts_verified: int
    artifacts_verified: int
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_keys(spec: str) -> list[VerifyingKey]:
    """Comma-separated hex public keys -> verifying keys (a trusted set, for key rotation)."""
    keys = []
    for h in (x.strip() for x in spec.split(",")):
        if not h:
            continue
        try:
            raw = bytes.fromhex(h)
        except ValueError as exc:
            raise ConfigError(f"invalid public key {h[:16]!r}: not hex (expected 64 hex chars)") from exc
        keys.append(VerifyingKey.from_bytes(raw))
    if not keys:
        raise IntegrityError("no trusted public keys given")
    return keys


def trusted_key_for(run_dir: str | Path, trusted: VerifyingKey | list[VerifyingKey]) -> VerifyingKey:
    """The key from ``trusted`` that signed this run (fail-closed if none does).

    Supports auditor key rotation: keep old and new public keys in the trusted set; each run
    is verified against the one recorded in it, which must be in the set.
    """
    keys = trusted if isinstance(trusted, list) else [trusted]
    stored = (Path(run_dir) / "auditor_pubkey.hex").read_text().strip()
    for k in keys:
        if k.to_bytes().hex() == stored:
            return k
    raise IntegrityError("run was audited by a key that is not in the trusted set")


def verify_run_dir(run_dir: str | Path, verifying_key: VerifyingKey | None = None) -> VerifyReport:
    d = Path(run_dir)
    cfg = read_run_config(d)
    key = verifying_key or VerifyingKey.from_bytes(
        bytes.fromhex((d / "auditor_pubkey.hex").read_text().strip())
    )
    errors: list[str] = []
    sm = StateMachine(cfg.run_id, key, d / "transitions.jsonl")  # verifies the hash chain
    verdicts = {}
    for vf in sorted((d / "verdicts").glob("*.json")) if (d / "verdicts").exists() else []:
        v = SignedVerdict.model_validate_json(vf.read_text())
        try:
            from openspecializer.auditor.auditor import verify_verdict

            verify_verdict(v, key)
            verdicts[v.verdict_id] = v
        except IntegrityError as exc:
            errors.append(f"{vf.name}: {exc}")
    for rec in sm.records:
        if rec.verdict_id and rec.verdict_id not in verdicts:
            errors.append(f"transition {rec.seq} references missing/invalid verdict {rec.verdict_id}")
    store = ArtifactStore(d / "artifacts")
    n_art = 0
    # Every artifact and every stored payload is checked, not only the final bindings: a
    # rollback drops the candidate from the bindings but its evidence must still be intact.
    bound = set(sm.bindings().values())
    for rec in sm.records:
        bound |= set(rec.input_artifacts.values()) | set(rec.output_artifacts.values())
    known = set(store.artifact_ids())
    for aid in sorted(bound - known):
        errors.append(f"transition log references missing artifact {aid}")
    for aid in sorted(known):
        try:
            store.get_payload(store.get(aid).payload_sha256)
            n_art += 1
        except IntegrityError as exc:
            errors.append(str(exc))
    for digest in store.payload_digests():
        try:
            store.get_payload(digest)
        except IntegrityError as exc:
            if str(exc) not in errors:
                errors.append(str(exc))
    return VerifyReport(
        cfg.run_id, len(sm.records), sm.state.value, sm.head_hash, len(verdicts), n_art, errors
    )


def replay(run_dir: str | Path, auditor_key: SigningKey, base_dir: str | Path = ".") -> tuple[bool, str, str]:
    """Re-execute a run from its immutable config in a scratch dir and compare head hashes."""
    from openspecializer.engine import Engine

    d = Path(run_dir)
    cfg = read_run_config(d)
    original = StateMachine(cfg.run_id, auditor_key.verifying_key, d / "transitions.jsonl").head_hash
    with (
        tempfile.TemporaryDirectory() as tmp,
        Engine(cfg, tmp, auditor_key=auditor_key, base_dir=base_dir) as eng,
    ):
        # Human approvals are inputs, not outputs: carry them over so a governed run replays.
        src = d / "approvals"
        if src.exists():
            shutil.copytree(src, eng.workdir / "approvals", dirs_exist_ok=True)
        result = eng.run()
    return result.head_hash == original, original, result.head_hash


def dump(report: VerifyReport) -> str:
    return json.dumps({**report.__dict__, "ok": report.ok}, indent=2, sort_keys=True)
