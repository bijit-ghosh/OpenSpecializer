"""Human-in-the-loop governance: k-of-n Ed25519-signed promotion approvals.

The set of approver public keys and the quorum are part of the run config, so they are
hashed into the run id and cannot be changed after the fact. An approval signs one exact
``(run_id, candidate artifact id, gate)`` triple, so it cannot be replayed onto another run
or onto a different candidate. Approvals are presented to the Auditor as an artifact; the
Auditor verifies every signature itself and blocks on any valid rejection (a veto) or a
missing quorum.

Workflow::

    openspecializer run cfg.yaml            # pauses at GATE_REVIEW, writes approvals/REQUEST.json
    openspecializer approve RUN_DIR --key alice.pem --comment "reviewed flips"
    openspecializer approve RUN_DIR --key bob.pem
    openspecializer run cfg.yaml            # resumes; the Auditor checks the quorum
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from openspecializer.core.errors import IntegrityError
from openspecializer.core.hashing import canonical_json
from openspecializer.core.schemas import ApprovalBody, GovernanceConfig, SignedApproval
from openspecializer.core.signing import SigningKey, VerifyingKey

APPROVALS_DIR = "approvals"
REQUEST_FILE = "REQUEST.json"


def sign_approval(
    key: SigningKey,
    *,
    run_id: str,
    subject: str,
    decision: Literal["approve", "reject"] = "approve",
    comment: str = "",
) -> SignedApproval:
    body = ApprovalBody(
        run_id=run_id,
        subject=subject,
        decision=decision,
        approver=key.verifying_key.to_bytes().hex(),
        comment=comment,
    )
    return SignedApproval(body=body, signature=key.sign(canonical_json(body).encode()))


def verify_approval(a: SignedApproval, governance: GovernanceConfig, *, run_id: str, subject: str) -> None:
    """Raise :class:`IntegrityError` unless ``a`` is a valid approval for this run and subject."""
    if a.body.approver not in governance.approvers:
        raise IntegrityError("approval signed by a key that is not an authorised approver")
    if a.body.run_id != run_id:
        raise IntegrityError("approval belongs to another run")
    if a.body.subject != subject:
        raise IntegrityError("approval is for a different candidate artifact")
    vk = VerifyingKey.from_bytes(bytes.fromhex(a.body.approver))
    try:
        vk.verify(canonical_json(a.body).encode(), a.signature, vk.key_id)
    except IntegrityError as exc:
        raise IntegrityError("invalid approval signature") from exc


@dataclass
class Tally:
    quorum: int
    approved_by: list[str] = field(default_factory=list)
    rejected_by: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)

    @property
    def vetoed(self) -> bool:
        return bool(self.rejected_by)

    @property
    def satisfied(self) -> bool:
        return not self.vetoed and len(self.approved_by) >= self.quorum

    @property
    def decided(self) -> bool:
        """True once the gate can be judged: quorum met, or vetoed."""
        return self.satisfied or self.vetoed

    def to_dict(self) -> dict[str, Any]:
        return {
            "quorum": self.quorum,
            "approved_by": self.approved_by,
            "rejected_by": self.rejected_by,
            "invalid": self.invalid,
            "satisfied": self.satisfied,
        }


def tally(
    approvals: Iterable[SignedApproval], governance: GovernanceConfig, *, run_id: str, subject: str
) -> Tally:
    """Count distinct valid approvers. Invalid approvals are reported, never counted."""
    t = Tally(quorum=governance.quorum)
    seen: set[str] = set()
    for a in approvals:
        try:
            verify_approval(a, governance, run_id=run_id, subject=subject)
        except IntegrityError as exc:
            t.invalid.append(f"{a.body.approver[:16]}: {exc}")
            continue
        if a.body.approver in seen:
            continue  # one vote per approver; the first file (sorted) wins
        seen.add(a.body.approver)
        (t.approved_by if a.body.decision == "approve" else t.rejected_by).append(a.body.approver)
    t.approved_by.sort()
    t.rejected_by.sort()
    return t


def approvals_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / APPROVALS_DIR


def load_approvals(run_dir: str | Path) -> list[SignedApproval]:
    d = approvals_dir(run_dir)
    if not d.exists():
        return []
    return [
        SignedApproval.model_validate_json(p.read_text())
        for p in sorted(d.glob("*.json"))
        if p.name != REQUEST_FILE
    ]


def write_request(run_dir: str | Path, request: dict[str, Any]) -> Path:
    d = approvals_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / REQUEST_FILE
    p.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    return p


def read_request(run_dir: str | Path) -> dict[str, Any]:
    p = approvals_dir(run_dir) / REQUEST_FILE
    if not p.exists():
        raise FileNotFoundError(f"no pending approval request at {p}")
    data: dict[str, Any] = json.loads(p.read_text())
    return data


def submit(run_dir: str | Path, approval: SignedApproval) -> Path:
    """Write ``approval`` into the run's approvals directory (one file per approver, 0600)."""
    d = approvals_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{approval.body.approver[:16]}.json"
    fd = os.open(p, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(canonical_json(approval))
    return p


def payload(approvals: Sequence[SignedApproval]) -> list[dict[str, Any]]:
    return [a.model_dump(mode="json") for a in approvals]
