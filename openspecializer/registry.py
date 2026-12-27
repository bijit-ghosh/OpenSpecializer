"""Champion registry: the system of record for *which* variant serves each tenant/domain/task.

Continuous specialization loop::

    champion = registry.champion(key)             # current production variant
    Engine(cfg, ..., champion=champion).run()     # specialise against it
    registry.register(run_dir, auditor_key)       # only verified, promoted runs get in

Guarantees:

* **Append-only and hash-chained** (like the transition log); any edit breaks ``verify()``.
* **Evidence-gated.** ``register`` re-verifies the run directory against a *pinned* auditor
  public key supplied by the caller (never the key stored in the run directory) and requires
  ``COMPLETED`` with a PASS promotion verdict.
* **No stale overwrites.** A run must have been evaluated against the registry's *current*
  champion; a run that beat an older champion cannot replace a newer one.
* **Rollback is a new entry**, restoring the previous champion with a recorded reason.
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.config import read_run_config
from openspecializer.core.errors import IntegrityError
from openspecializer.core.hashing import canonical_json
from openspecializer.core.schemas import GENESIS_HASH, RegistryEntry, RunConfig, SignedVerdict
from openspecializer.core.signing import VerifyingKey
from openspecializer.core.state_machine import StateMachine
from openspecializer.core.states import State
from openspecializer.modeling import VariantSpec


def registry_key(cfg: RunConfig) -> str:
    return f"{cfg.tenant}/{cfg.domain}/{cfg.task.name}"


class Registry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.entries: list[RegistryEntry] = []
        if self.path.exists():
            self._load()

    # -- persistence --------------------------------------------------------------------------
    def _load(self) -> None:
        prev = GENESIS_HASH
        entries: list[RegistryEntry] = []
        for i, line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
            e = RegistryEntry.model_validate_json(line)
            if e.seq != i or e.prev_hash != prev or e.compute_hash() != e.entry_hash:
                raise IntegrityError(f"registry: hash chain broken at line {i + 1}")
            if VariantSpec.model_validate(e.variant).variant_id != e.variant_id:
                raise IntegrityError(f"registry: variant does not match its id at line {i + 1}")
            prev = e.entry_hash
            entries.append(e)
        self.entries = entries

    def verify(self) -> None:
        """Re-read and re-verify the whole chain from disk (raises :class:`IntegrityError`)."""
        self._load()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(f"{self.path}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if self.path.exists():
                self._load()  # pick up appends by other writers before deciding
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _append(self, **fields: object) -> RegistryEntry:
        prev = self.entries[-1].entry_hash if self.entries else GENESIS_HASH
        e = RegistryEntry.model_validate({"seq": len(self.entries), "prev_hash": prev, **fields})
        e = e.model_copy(update={"entry_hash": e.compute_hash()})
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(canonical_json(e) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.entries.append(e)
        return e

    # -- queries ------------------------------------------------------------------------------
    def history(self, key: str) -> list[RegistryEntry]:
        return [e for e in self.entries if e.key == key]

    def current(self, key: str) -> RegistryEntry | None:
        h = self.history(key)
        return h[-1] if h else None

    def champion(self, key: str) -> VariantSpec | None:
        cur = self.current(key)
        return None if cur is None else VariantSpec.model_validate(cur.variant)

    def keys(self) -> list[str]:
        return sorted({e.key for e in self.entries})

    # -- mutations ----------------------------------------------------------------------------
    def register(self, run_dir: str | Path, auditor_key: VerifyingKey | list[VerifyingKey]) -> RegistryEntry:
        from openspecializer.auditor.auditor import verify_verdict
        from openspecializer.verify import trusted_key_for, verify_run_dir

        d = Path(run_dir)
        try:
            auditor_key = trusted_key_for(d, auditor_key)
        except IntegrityError as exc:
            raise IntegrityError(f"run failed verification: {exc}") from exc
        rep = verify_run_dir(d, auditor_key)
        if not rep.ok:
            raise IntegrityError(f"run failed verification: {rep.errors}")
        cfg = read_run_config(d)
        sm = StateMachine(cfg.run_id, auditor_key, d / "transitions.jsonl")
        if sm.state != State.COMPLETED:
            raise IntegrityError(f"only COMPLETED runs can be registered (run is {sm.state})")
        promo = next(
            (
                r
                for r in sm.records
                if r.from_state == State.GATE_REVIEW and r.to_state == State.ROUTE_PROMOTE
            ),
            None,
        )
        if promo is None or promo.verdict_id is None:
            raise IntegrityError("run has no audited promotion transition")
        verdict = next(
            (
                v
                for p in sorted((d / "verdicts").glob("*.json"))
                if (v := SignedVerdict.model_validate_json(p.read_text())).verdict_id == promo.verdict_id
            ),
            None,
        )
        if verdict is None or not verdict.passed:
            raise IntegrityError("promotion verdict missing or not PASS")
        verify_verdict(verdict, auditor_key)
        store = ArtifactStore(d / "artifacts")
        b = sm.bindings()
        cand_aid = b["variant:candidate"]
        cand = VariantSpec.model_validate(store.load(cand_aid))
        champ_used = VariantSpec.model_validate(store.load(b["variant:champion"]))
        key = registry_key(cfg)
        with self._locked():
            if any(e.run_id == cfg.run_id and e.action == "promote" for e in self.history(key)):
                raise IntegrityError(f"run {cfg.run_id} is already registered")
            cur = self.current(key)
            if cur is not None and champ_used.variant_id != cur.variant_id:
                raise IntegrityError(
                    f"stale run: evaluated against champion {champ_used.variant_id}, but the current "
                    f"champion for {key} is {cur.variant_id}; re-run against the current champion"
                )
            return self._append(
                key=key,
                action="promote",
                run_id=cfg.run_id,
                variant_id=cand.variant_id,
                variant_artifact_id=cand_aid,
                variant=cand.model_dump(mode="json"),
                auditor_key_id=auditor_key.key_id,
                promotion_verdict_id=verdict.verdict_id,
                run_head_hash=sm.head_hash,
                reason="auditor PASS + monitor PASS",
            )

    def rollback(self, key: str, reason: str) -> RegistryEntry:
        """Restore the champion that preceded the current one (a new, auditable entry)."""
        if not reason.strip():
            raise ValueError("a rollback reason is required")
        with self._locked():
            # Walk the effective champion stack: promotes push, rollbacks pop.
            stack: list[RegistryEntry] = []
            for e in self.history(key):
                if e.action == "promote":
                    stack.append(e)
                else:
                    stack.pop()
            if len(stack) < 2:
                raise IntegrityError(f"no earlier champion to roll back to for {key}")
            target = stack[-2]
            return self._append(
                key=key,
                action="rollback",
                run_id=target.run_id,
                variant_id=target.variant_id,
                variant_artifact_id=target.variant_artifact_id,
                variant=target.variant,
                auditor_key_id=target.auditor_key_id,
                promotion_verdict_id=target.promotion_verdict_id,
                run_head_hash=target.run_head_hash,
                reason=reason,
            )
