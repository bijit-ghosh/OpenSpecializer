"""Deterministic state machine with a hash-chained, append-only transition log.

* :func:`guard` is a **pure function** of (current state, target state, verdict, verifying key,
  run id, evidence hashes). It has no side effects and reads no mutable state.
* :class:`StateMachine` owns the log. Every transition appends a :class:`TransitionRecord`
  whose ``record_hash`` chains to the previous record; the log is persisted (fsync'd JSONL)
  before the in-memory state changes, giving crash-safe checkpoint/resume.
* Rollback is a first-class transition to ``ROLLED_BACK`` carrying the last-known-good
  bindings (the champion), so the rollback target is itself in the audited log.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from openspecializer.core.errors import GateBlockedError, IntegrityError, InvalidTransitionError
from openspecializer.core.hashing import canonical_json
from openspecializer.core.schemas import GENESIS_HASH, SignedVerdict, TransitionRecord
from openspecializer.core.signing import VerifyingKey
from openspecializer.core.states import AUDITED_TRANSITIONS, TERMINAL_STATES, State, is_legal


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str


def guard(
    src: State,
    dst: State,
    *,
    run_id: str,
    verdict: SignedVerdict | None,
    verifying_key: VerifyingKey,
    evidence_hashes: tuple[str, ...],
    attempt: int,
) -> GuardResult:
    """Pure transition guard. Escapes (FAILED / ROLLED_BACK) need no verdict."""
    if not is_legal(src, dst):
        return GuardResult(False, f"illegal transition {src}->{dst}")
    if dst in (State.FAILED, State.ROLLED_BACK):
        return GuardResult(True, "escape transition")
    if (src, dst) not in AUDITED_TRANSITIONS:  # pragma: no cover - table invariant
        return GuardResult(False, "unaudited forward transition")
    if verdict is None:
        return GuardResult(False, "forward transition requires an auditor verdict")
    try:
        verifying_key.verify(canonical_json(verdict.body).encode(), verdict.signature, verdict.key_id)
    except IntegrityError as exc:
        return GuardResult(False, str(exc))
    b = verdict.body
    if (b.run_id, b.gate_from, b.gate_to, b.attempt) != (run_id, src, dst, attempt):
        return GuardResult(False, "verdict is for a different run, gate or attempt (replay)")
    if b.subject_hashes != tuple(sorted(evidence_hashes)):
        return GuardResult(False, "verdict does not cover the presented artifacts")
    if not verdict.passed:
        failed = [c.name for c in b.checks if not c.passed]
        return GuardResult(False, f"auditor BLOCK: {failed}")
    return GuardResult(True, "auditor PASS")


class StateMachine:
    def __init__(self, run_id: str, verifying_key: VerifyingKey, log_path: str | Path | None = None) -> None:
        self.run_id = run_id
        self.key = verifying_key
        self.log_path = Path(log_path) if log_path else None
        self.records: list[TransitionRecord] = []
        self.state = State.INGEST
        if self.log_path and self.log_path.exists():
            self._resume()

    # -- persistence --------------------------------------------------------------------------
    def _resume(self) -> None:
        if self.log_path is None:  # pragma: no cover - only called when a log exists
            raise IntegrityError("no transition log to resume from")
        prev = GENESIS_HASH
        state = State.INGEST
        for i, line in enumerate(self.log_path.read_text(encoding="utf-8").splitlines()):
            rec = TransitionRecord.model_validate_json(line)
            if rec.seq != i or rec.run_id != self.run_id:
                raise IntegrityError(f"transition log: bad seq/run at line {i + 1}")
            if rec.prev_hash != prev or rec.compute_hash() != rec.record_hash:
                raise IntegrityError(f"transition log: hash chain broken at line {i + 1}")
            if rec.from_state != state or not is_legal(rec.from_state, rec.to_state):
                raise IntegrityError(f"transition log: illegal history at line {i + 1}")
            prev, state = rec.record_hash, rec.to_state
            self.records.append(rec)
        self.state = state

    def _append(self, rec: TransitionRecord) -> None:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(canonical_json(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        self.records.append(rec)
        self.state = rec.to_state

    # -- API ----------------------------------------------------------------------------------
    @property
    def head_hash(self) -> str:
        return self.records[-1].record_hash if self.records else GENESIS_HASH

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def transition(
        self,
        dst: State,
        *,
        reason: str,
        verdict: SignedVerdict | None = None,
        inputs: dict[str, str] | None = None,
        outputs: dict[str, str] | None = None,
        attempt: int = 0,
    ) -> TransitionRecord:
        inputs = dict(inputs or {})
        outputs = dict(outputs or {})
        g = guard(
            self.state,
            dst,
            run_id=self.run_id,
            verdict=verdict,
            verifying_key=self.key,
            evidence_hashes=tuple(outputs.values()),
            attempt=attempt,
        )
        if not g.allowed:
            if not is_legal(self.state, dst):
                raise InvalidTransitionError(g.reason)
            raise GateBlockedError(g.reason, verdict)
        rec = TransitionRecord(
            seq=len(self.records),
            run_id=self.run_id,
            from_state=self.state,
            to_state=dst,
            attempt=attempt,
            reason=reason,
            input_artifacts=inputs,
            output_artifacts=outputs,
            verdict_id=verdict.verdict_id if verdict else None,
            prev_hash=self.head_hash,
        )
        rec = rec.model_copy(update={"record_hash": rec.compute_hash()})
        self._append(rec)
        return rec

    def bindings(self) -> dict[str, str]:
        """Accumulated role -> artifact bindings from the log (for resume)."""
        out: dict[str, str] = {}
        for r in self.records:
            out.update(r.output_artifacts)
        return out

    def last_known_good(self) -> dict[str, str]:
        """Champion bindings: what production should run after a rollback."""
        b = self.bindings()
        return {k: v for k, v in b.items() if k in ("variant:champion", "routing:champion_policy")}
