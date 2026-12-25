"""Signed promotion provenance: an in-toto Statement wrapped in a DSSE envelope.

``attest`` turns a *verified* run directory into a portable statement that a downstream
deployer can check without trusting the pipeline: which exact artifacts (by SHA-256 of their
payloads) were promoted, under which config, policy and auditor key, with which signed
promotion verdict and transition-log head. The envelope follows the DSSE spec (pre-auth
encoding ``PAE``) so standard supply-chain tooling can parse it; the signature is Ed25519.

Sign with a dedicated release key (``openspecializer keygen``), not necessarily the auditor
key: the attestation asserts "this verified run produced these bytes", the verdicts inside it
remain signed by the Auditor.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from openspecializer import __version__
from openspecializer.core.errors import IntegrityError
from openspecializer.core.signing import SigningKey, VerifyingKey

STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PREDICATE_TYPE = "urn:openspecializer:predicate:promotion:v1"
PAYLOAD_TYPE = "application/vnd.in-toto+json"
SUBJECT_ROLES = ("variant:candidate", "routing:policy", "eval:candidate", "monitor:report")


def pae(payload_type: str, payload: bytes) -> bytes:
    """DSSE v1 pre-authentication encoding."""
    t = payload_type.encode()
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def build_statement(run_dir: str | Path) -> dict[str, Any]:
    from openspecializer.core.artifacts import ArtifactStore
    from openspecializer.ops import _load, _verdicts
    from openspecializer.report import _all_bindings
    from openspecializer.verify import verify_run_dir

    d = Path(run_dir)
    rep = verify_run_dir(d)
    if not rep.ok:
        raise IntegrityError(f"refusing to attest an unverifiable run: {rep.errors}")
    cfg, sm = _load(d)
    b = _all_bindings(sm)
    store = ArtifactStore(d / "artifacts")
    subjects = [
        {
            "name": f"{cfg.run_id}/{role}",
            "digest": {"sha256": store.get(b[role]).payload_sha256.split(":", 1)[1]},
            "annotations": {"artifact_id": b[role], "kind": store.get(b[role]).kind.value},
        }
        for role in SUBJECT_ROLES
        if role in b
    ]
    if not subjects:
        raise IntegrityError("run has no attestable artifacts")
    promo = next((v for v in _verdicts(d) if v.body.gate_from == "GATE_REVIEW"), None)
    return {
        "_type": STATEMENT_TYPE,
        "subject": subjects,
        "predicateType": PREDICATE_TYPE,
        "predicate": {
            "run_id": cfg.run_id,
            "config_hash": cfg.config_hash,
            "tenant": cfg.tenant,
            "domain": cfg.domain,
            "task": cfg.task.name,
            "base_model": cfg.base_model.model_dump(mode="json"),
            "final_state": sm.state.value,
            "promoted": sm.state.value == "COMPLETED",
            "transition_log_head": sm.head_hash,
            "auditor_key_id": sm.key.key_id,
            "promotion_verdict": None
            if promo is None
            else {
                "verdict_id": promo.verdict_id,
                "decision": promo.body.decision.value,
                "policy_hash": promo.body.policy_hash,
                "auditor_version": promo.body.auditor_version,
            },
            "builder": {"id": f"openspecializer/{__version__}"},
        },
    }


def _b64(b: bytes) -> str:
    return base64.standard_b64encode(b).decode()


def sign_statement(statement: dict[str, Any], key: SigningKey) -> dict[str, Any]:
    payload = json.dumps(statement, sort_keys=True, separators=(",", ":")).encode()
    sig = bytes.fromhex(key.sign(pae(PAYLOAD_TYPE, payload)))
    return {
        "payloadType": PAYLOAD_TYPE,
        "payload": _b64(payload),
        "signatures": [{"keyid": key.key_id, "sig": _b64(sig)}],
    }


def attest(run_dir: str | Path, key: SigningKey) -> dict[str, Any]:
    return sign_statement(build_statement(run_dir), key)


def verify_envelope(envelope: dict[str, Any], keys: list[VerifyingKey]) -> dict[str, Any]:
    """Verify a DSSE envelope against trusted keys and return the in-toto statement."""
    if envelope.get("payloadType") != PAYLOAD_TYPE:
        raise IntegrityError("unexpected DSSE payload type")
    try:
        payload = base64.b64decode(envelope["payload"], validate=True)
    except (KeyError, ValueError) as exc:
        raise IntegrityError("malformed DSSE payload") from exc
    trusted = {k.key_id: k for k in keys}
    msg = pae(PAYLOAD_TYPE, payload)
    for s in envelope.get("signatures", []):
        k = trusted.get(s.get("keyid", ""))
        if k is None:
            continue
        try:
            k.verify(msg, base64.b64decode(s["sig"], validate=True).hex(), k.key_id)
        except (IntegrityError, KeyError, ValueError):
            continue
        statement: dict[str, Any] = json.loads(payload)
        if statement.get("_type") != STATEMENT_TYPE or statement.get("predicateType") != PREDICATE_TYPE:
            raise IntegrityError("not an OpenSpecializer promotion statement")
        return statement
    raise IntegrityError("no valid signature from a trusted key")


def check_against_run(statement: dict[str, Any], run_dir: str | Path) -> None:
    """Raise unless the statement describes exactly the artifacts in ``run_dir``."""
    fresh = build_statement(run_dir)
    if fresh["subject"] != statement["subject"]:
        raise IntegrityError("attested subjects do not match the run's artifacts")
    for k in ("run_id", "config_hash", "transition_log_head", "final_state", "promotion_verdict"):
        if fresh["predicate"][k] != statement["predicate"][k]:
            raise IntegrityError(f"attested {k} does not match the run")
