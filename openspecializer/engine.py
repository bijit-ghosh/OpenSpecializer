"""The orchestrator: drives agents through the state machine behind Auditor gates.

Execution contract per stage::

    for attempt in range(max_retries + 1):
        run agent under a BudgetMeter          # exceptions & budget overruns -> retry
        present evidence -> Auditor.review     # signed PASS/BLOCK
        StateMachine.transition(next, verdict) # pure guard verifies signature & coverage
    BLOCK      -> ROLLED_BACK (to last-known-good champion bindings), no retry (deterministic)
    exhausted  -> FAILED (before promotion) / ROLLED_BACK (after promotion began)

Every step emits telemetry; nothing is retried or skipped silently.
"""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openspecializer.agents import (
    APOAgent,
    AutoraterBundle,
    BaselineAgent,
    DPOAgent,
    GateReviewAgent,
    HygieneAgent,
    IngestAgent,
    LoRAAgent,
    MonitorAgent,
    RoutePromoteAgent,
    ShadowAgent,
    StageContext,
)
from openspecializer.auditor.auditor import Auditor, GateEvidence
from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.budget import BudgetMeter
from openspecializer.core.errors import ConcurrencyError, GateBlockedError, OpenSpecializerError
from openspecializer.core.hashing import canonical_json
from openspecializer.core.schemas import ArtifactKind, EventKind, RunConfig, SignedVerdict
from openspecializer.core.signing import SigningKey
from openspecializer.core.state_machine import StateMachine
from openspecializer.core.states import State
from openspecializer.governance import load_approvals, tally, write_request
from openspecializer.governance import payload as approvals_payload
from openspecializer.harness import DEFAULT_HARNESS, EvalHarness
from openspecializer.modeling import ModelClient, ReferenceModel, VariantSpec
from openspecializer.telemetry.events import JsonlSink, Sink, Telemetry
from openspecializer.telemetry.resources import collect_resource_metrics

_METHOD_STATE = {"apo": State.ADAPT_APO, "lora": State.ADAPT_LORA, "dpo": State.ADAPT_DPO}
_PROMOTION_STARTED = frozenset({State.ROUTE_PROMOTE, State.MONITOR})


def plan(config: RunConfig) -> list[State]:
    """The deterministic forward path for a config."""
    return [
        State.INGEST,
        State.HYGIENE,
        State.BASELINE_EVAL,
        *(_METHOD_STATE[m] for m in config.adapt.methods),
        State.SHADOW_EVAL,
        State.GATE_REVIEW,
        State.ROUTE_PROMOTE,
        State.MONITOR,
        State.COMPLETED,
    ]


@dataclass
class RunResult:
    run_id: str
    final_state: State
    bindings: dict[str, str]
    verdicts: list[SignedVerdict]
    log_path: Path
    head_hash: str
    blocked_by: list[str] = field(default_factory=list)
    awaiting_approval: bool = False
    approval_request: Path | None = None

    @property
    def promoted(self) -> bool:
        return self.final_state == State.COMPLETED


class Engine:
    def __init__(
        self,
        config: RunConfig,
        workdir: str | Path,
        *,
        auditor_key: SigningKey,
        base_dir: str | Path = ".",
        sinks: Sequence[Sink] | None = None,
        model_factory: Callable[[VariantSpec], ModelClient] = ReferenceModel,
        champion: VariantSpec | None = None,
        autorater: AutoraterBundle | None = None,
        monitor_traffic: list[dict[str, Any]] | None = None,
        harness: EvalHarness = DEFAULT_HARNESS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = config
        self.workdir = Path(workdir) / config.run_id
        self._lock_fd = -1
        self.workdir.mkdir(parents=True, exist_ok=True)
        # Single-writer guarantee: an exclusive advisory lock on the run directory for the
        # engine's lifetime, so an overlapping retry of the same job cannot interleave the log.
        fd = os.open(self.workdir / ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise ConcurrencyError(f"run directory {self.workdir} is locked by another engine") from exc
        self._lock_fd = fd
        self.store = ArtifactStore(self.workdir / "artifacts")
        self.harness = harness
        self.auditor = Auditor(config, self.store, auditor_key, model_factory=model_factory, harness=harness)
        self.sm = StateMachine(config.run_id, self.auditor.verifying_key, self.workdir / "transitions.jsonl")
        self.telemetry = Telemetry(
            run_id=config.run_id,
            tenant=config.tenant,
            domain=config.domain,
            sinks=list(sinks) if sinks else [JsonlSink(self.workdir / "telemetry.jsonl")],
        )
        self.model_factory = model_factory
        self.clock = clock
        self.agents: dict[State, Any] = {
            State.INGEST: IngestAgent(Path(base_dir)),
            State.HYGIENE: HygieneAgent(),
            State.BASELINE_EVAL: BaselineAgent(champion),
            State.ADAPT_APO: APOAgent(),
            State.ADAPT_LORA: LoRAAgent(),
            State.ADAPT_DPO: DPOAgent(),
            State.SHADOW_EVAL: ShadowAgent(),
            State.GATE_REVIEW: GateReviewAgent(autorater),
            State.ROUTE_PROMOTE: RoutePromoteAgent(),
            State.MONITOR: MonitorAgent(monitor_traffic),
        }
        (self.workdir / "config.json").write_text(canonical_json(config))
        (self.workdir / "auditor_pubkey.hex").write_text(self.auditor.verifying_key.to_bytes().hex())
        self.verdicts: list[SignedVerdict] = []
        self.blocked_by: list[str] = []
        self.approval_request: Path | None = None

    def close(self) -> None:
        """Release the run-directory lock (idempotent)."""
        if self._lock_fd >= 0:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = -1

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_lock_fd", -1) >= 0:
            self.close()

    def _next(self, state: State) -> State:
        path = plan(self.cfg)
        return path[path.index(state) + 1]

    def _escape(
        self, reason: str, *, verdict: SignedVerdict | None = None, evidence: dict[str, str] | None = None
    ) -> None:
        dst = State.ROLLED_BACK if self.sm.state in _PROMOTION_STARTED else State.FAILED
        if self.blocked_by:
            dst = State.ROLLED_BACK
        src = self.sm.state
        # The escape record binds the rollback target (outputs) *and* what was judged (inputs +
        # the BLOCK verdict id), so the log alone explains every rollback.
        rec = self.sm.transition(
            dst, reason=reason, verdict=verdict, inputs=evidence, outputs=self.sm.last_known_good()
        )
        self.telemetry.emit(
            EventKind.TRANSITION,
            f"{src}->{dst}",
            state=dst,
            attributes={
                "reason": reason,
                "record_hash": rec.record_hash,
                "rollback_to": str(rec.output_artifacts),
            },
        )

    def step(self) -> State:
        """Execute exactly one stage (with bounded retries) and its gate. Returns new state."""
        state = self.sm.state
        if self.sm.terminal:
            return state
        if state not in plan(self.cfg):
            self._escape(f"state {state} not in plan")
            return self.sm.state
        dst = self._next(state)
        budget = self.cfg.budgets[state]
        last_error = ""
        for attempt in range(budget.max_retries + 1):
            meter = BudgetMeter(state.value, budget, clock=self.clock)
            ctx = StageContext(
                config=self.cfg,
                state=state,
                bindings=self.sm.bindings(),
                meter=meter,
                telemetry=self.telemetry,
                model_factory=self._metered_factory(meter),
                _store=self.store,
                harness=self.harness,
            )
            try:
                self.agents[state].run(ctx)
                meter.check()
            except OpenSpecializerError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            except (ValueError, KeyError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if (
                    state == State.GATE_REVIEW
                    and self.cfg.governance.quorum > 0
                    and self._await_approvals(ctx)
                ):
                    return state  # paused: no transition until the quorum is met or vetoed
                return self._gate(state, dst, attempt, ctx, meter)
            self.telemetry.emit(
                EventKind.ERROR,
                "stage_attempt_failed",
                state=state,
                attributes={"attempt": attempt, "error": last_error},
                span_scope=(state.value, str(attempt)),
            )
        self._escape(f"retries exhausted in {state}: {last_error}")
        return self.sm.state

    def _metered_factory(self, meter: BudgetMeter) -> Callable[[VariantSpec], ModelClient]:
        def make(spec: VariantSpec) -> ModelClient:
            client: ModelClient = meter.guard(self.model_factory(spec))
            return client

        return make

    @property
    def awaiting_approval(self) -> bool:
        return self.approval_request is not None

    def _await_approvals(self, ctx: StageContext) -> bool:
        """Collect human approvals; True = still pending (a request file has been written)."""
        gov = self.cfg.governance
        subject = ctx.aid("variant:candidate")
        approvals = load_approvals(self.workdir)
        t = tally(approvals, gov, run_id=self.cfg.run_id, subject=subject)
        if t.decided:
            self.approval_request = None
            ctx.put(
                "governance:approvals",
                ArtifactKind.EVAL_REPORT,
                approvals_payload(approvals),
                parents=(subject,),
            )
            self.telemetry.emit(
                EventKind.APPROVAL, "approvals.decided", state=ctx.state, attributes=t.to_dict()
            )
            return False
        cand = ctx.load("eval:candidate")
        base = ctx.load("eval:baseline")
        request: dict[str, Any] = {
            "run_id": self.cfg.run_id,
            "subject": subject,
            "gate": "GATE_REVIEW->ROUTE_PROMOTE",
            "quorum": gov.quorum,
            "approvers": list(gov.approvers),
            "tally": t.to_dict(),
            "candidate_accuracy": cand["accuracy"],
            "champion_accuracy": base["accuracy"],
            "explanation": ctx.load("interpret:report")["summary"],
            "how_to_approve": f"openspecializer approve {self.workdir} --key <approver.pem>",
        }
        if "safety:redteam" in ctx.produced:
            request["redteam"] = {
                arm: {k: v[k] for k in ("worst_robust_accuracy", "injection_success_rate")}
                for arm, v in ctx.load("safety:redteam").items()
            }
        self.approval_request = write_request(self.workdir, request)
        self.telemetry.emit(EventKind.APPROVAL, "approvals.pending", state=ctx.state, attributes=t.to_dict())
        return True

    def _gate(self, state: State, dst: State, attempt: int, ctx: StageContext, meter: BudgetMeter) -> State:
        bindings = {**self.sm.bindings(), **ctx.produced}
        metrics = meter.snapshot()
        self.telemetry.emit(
            EventKind.STAGE_METRICS,
            f"{state}.metrics",
            state=state,
            metrics={**metrics, **collect_resource_metrics()},
        )
        ev = GateEvidence(self.cfg.run_id, state, dst, attempt, bindings, metrics)
        verdict = self.auditor.review(ev)
        self.verdicts.append(verdict)
        (self.workdir / "verdicts").mkdir(exist_ok=True)
        (self.workdir / "verdicts" / f"{len(self.verdicts):02d}-{state}-{dst}.json").write_text(
            canonical_json(verdict)
        )
        self.telemetry.emit(
            EventKind.VERDICT,
            f"audit {state}->{dst}",
            state=state,
            artifact_version=bindings.get("variant:candidate"),
            attributes={
                "decision": verdict.body.decision.value,
                "verdict_id": verdict.verdict_id,
                "failed_checks": [c.name for c in verdict.body.checks if not c.passed],
            },
        )
        try:
            rec = self.sm.transition(
                dst,
                reason="auditor PASS",
                verdict=verdict,
                inputs=dict(ctx.bindings),
                outputs=bindings,
                attempt=attempt,
            )
        except GateBlockedError as exc:
            self.blocked_by = [c.name for c in verdict.body.checks if not c.passed]
            self._escape(f"gate {state}->{dst} blocked: {exc}", verdict=verdict, evidence=bindings)
            return self.sm.state
        self.telemetry.emit(
            EventKind.TRANSITION,
            f"{state}->{dst}",
            state=dst,
            artifact_version=bindings.get("variant:candidate"),
            attributes={"record_hash": rec.record_hash, "verdict_id": verdict.verdict_id},
        )
        return self.sm.state

    def run(self, *, max_steps: int | None = None) -> RunResult:
        steps = 0
        while not self.sm.terminal and (max_steps is None or steps < max_steps):
            self.step()
            if self.awaiting_approval:
                break
            steps += 1
        return RunResult(
            run_id=self.cfg.run_id,
            final_state=self.sm.state,
            bindings=self.sm.bindings(),
            verdicts=self.verdicts,
            log_path=self.sm.log_path or Path(),
            head_hash=self.sm.head_hash,
            blocked_by=self.blocked_by,
            awaiting_approval=self.awaiting_approval,
            approval_request=self.approval_request,
        )
