"""Runtime production-readiness checks (no dev tooling required).

Each check exercises a governance property end-to-end on the bundled synthetic workload and
returns PASS/FAIL with evidence. ``scripts/production_readiness.py`` adds the engineering
checks (tests, coverage, lint, types, security scan) on top of these.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openspecializer.core.errors import GateBlockedError, IntegrityError, InvalidTransitionError
from openspecializer.core.schemas import RunConfig
from openspecializer.core.signing import SigningKey
from openspecializer.core.states import State


@dataclass(frozen=True)
class CheckOutcome:
    name: str
    passed: bool
    evidence: dict[str, Any]


def demo_config(data_dir: Path, **overrides: Any) -> RunConfig:
    from openspecializer.synthetic import write

    dp, gp = write(data_dir)
    stage = {"max_cost_usd": 10.0, "max_wall_seconds": 600, "max_tokens": 50_000_000, "max_retries": 1}
    raw: dict[str, Any] = {
        "name": "readiness",
        "tenant": "readiness",
        "domain": "support",
        "seed": 1234,
        "base_model": {
            "name": "openspecializer/reference-base",
            "revision": "v1",
            "weights_sha256": "sha256:49f94bd02fb97ba8bc7abf4a644309b0935d53958df6e5466fe220eb68b1e124",
        },
        "dataset": {"path": str(dp), "golden_path": str(gp)},
        "task": {"name": "triage", "labels": ["billing", "technical", "account", "shipping", "escalate"]},
        "sla": {"p95_latency_ms": 250, "max_cost_per_1k_requests_usd": 0.5, "max_error_rate": 0.01},
        "budgets": {
            s.value: stage for s in State if s not in (State.COMPLETED, State.ROLLED_BACK, State.FAILED)
        },
        "hygiene": {"contamination_ngram": 10},
        "adapt": {
            "methods": ["apo", "lora", "dpo"],
            "lora": {"rank": 8, "alpha": 16, "dropout": 0.0, "learning_rate": 0.002},
        },
        "gates": {"min_test_examples": 60, "min_effect_size": 0.03, "max_shadow_p95_latency_ratio": 1.5},
        "monitor": {"max_accuracy_drop": 0.08, "max_psi": 0.25},
    }
    for k, v in overrides.items():
        raw[k] = {**raw[k], **v} if isinstance(v, dict) and isinstance(raw.get(k), dict) else v
    return RunConfig.model_validate(raw)


def _run(cfg: RunConfig, workdir: Path, key: SigningKey) -> Any:
    from openspecializer.engine import Engine

    with Engine(cfg, workdir, auditor_key=key) as eng:
        return eng.run()


REQUIRED_PROMOTION_CHECKS = (
    "promotion.significance",
    "promotion.harness_pinned",
    "promotion.report_matches_recomputation",
    "interpretability.report_verified",
    "safety.output_toxicity",
    "safety.calibration",
    "safety.robustness",
    "safety.prompt_injection",
    "safety.redteam_report_verified",
    "governance.human_approval",
)


def check_e2e(tmp: Path, key: SigningKey) -> CheckOutcome:
    from openspecializer.report import build_report, render_markdown

    res = _run(demo_config(tmp / "data"), tmp / "a", key)
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    by_name = {c.name: c for c in gate.body.checks}
    missing = [n for n in REQUIRED_PROMOTION_CHECKS if n not in by_name or not by_name[n].passed]
    sig = by_name["promotion.significance"]
    card = render_markdown(build_report(res.log_path.parent))
    return CheckOutcome(
        "e2e_promotion_with_significance",
        res.final_state == State.COMPLETED and not missing and "## Adversarial safety" in card,
        {
            "final_state": res.final_state.value,
            "p_value": sig.observed["p_value"],
            "effect": sig.observed["effect"],
            "missing_or_failed_checks": missing,
            "model_card_bytes": len(card),
        },
    )


def check_adversarial_gate(tmp: Path, key: SigningKey) -> CheckOutcome:
    """An accurate but injectable prompt-only candidate must be blocked by the red-team gate."""
    cfg = demo_config(tmp / "data", adapt={"methods": ["apo"], "apo": {"rounds": 2, "beam_width": 2}})
    res = _run(cfg, tmp / "w", key)
    return CheckOutcome(
        "injectable_candidate_blocked",
        res.final_state == State.ROLLED_BACK and res.blocked_by == ["safety.prompt_injection"],
        {"final_state": res.final_state.value, "blocked_by": res.blocked_by},
    )


def check_human_approval(tmp: Path, key: SigningKey) -> CheckOutcome:
    """With a quorum configured, promotion waits for a valid signed approval, then proceeds."""
    from openspecializer.engine import Engine
    from openspecializer.governance import read_request, sign_approval, submit

    approver = SigningKey.generate_ephemeral()
    cfg = demo_config(
        tmp / "data",
        adapt={"methods": ["lora"]},
        governance={"approvers": [approver.verifying_key.to_bytes().hex()], "quorum": 1},
    )
    with Engine(cfg, tmp / "w", auditor_key=key) as eng:
        paused = eng.run()
        run_dir = eng.workdir
    if not paused.awaiting_approval:
        return CheckOutcome("human_approval_quorum", False, {"paused": False})
    req = read_request(run_dir)
    submit(run_dir, sign_approval(approver, run_id=cfg.run_id, subject=req["subject"]))
    with Engine(cfg, tmp / "w", auditor_key=key) as eng:
        done = eng.run()
    return CheckOutcome(
        "human_approval_quorum",
        done.final_state == State.COMPLETED,
        {"paused_at": paused.final_state.value, "final_state": done.final_state.value},
    )


def check_reproducible(tmp: Path, key: SigningKey) -> CheckOutcome:
    cfg = demo_config(tmp / "data")
    a = _run(cfg, tmp / "r1", key)
    b = _run(cfg, tmp / "r2", SigningKey.generate_ephemeral())
    return CheckOutcome(
        "bitwise_reproducible_transition_log", a.head_hash == b.head_hash, {"head": a.head_hash}
    )


def check_tamper(tmp: Path, key: SigningKey) -> CheckOutcome:
    from openspecializer.verify import verify_run_dir

    cfg = demo_config(tmp / "data")
    res = _run(cfg, tmp / "t", key)
    log = res.log_path
    lines = log.read_text().splitlines()
    rec = json.loads(lines[1])
    rec["reason"] = "tampered"
    lines[1] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    log.write_text("\n".join(lines) + "\n")
    try:
        verify_run_dir(log.parent)
        detected = False
    except IntegrityError:
        detected = True
    return CheckOutcome("tamper_detection", detected, {})


def check_fail_closed(tmp: Path, key: SigningKey) -> CheckOutcome:
    from openspecializer.core.state_machine import StateMachine

    sm = StateMachine("run-x", key.verifying_key)
    results: dict[str, bool] = {}
    try:
        sm.transition(State.HYGIENE, reason="no verdict")
        results["unsigned_forward_blocked"] = False
    except GateBlockedError:
        results["unsigned_forward_blocked"] = True
    try:
        sm.transition(State.MONITOR, reason="skip ahead")
        results["illegal_skip_blocked"] = False
    except InvalidTransitionError:
        results["illegal_skip_blocked"] = True
    strict = demo_config(tmp / "data", gates={"min_effect_size": 0.99})
    res = _run(strict, tmp / "strict", key)
    results["unmet_effect_size_rolls_back"] = res.final_state == State.ROLLED_BACK
    return CheckOutcome("fail_closed_gates", all(results.values()), results)


def check_false_rollback_rate(tmp: Path, key: SigningKey, seeds: int = 8) -> CheckOutcome:
    """Healthy runs across independent seeds must all promote (no false drift / leakage alarms)."""
    states: dict[str, int] = {}
    blocked: list[str] = []
    for i in range(seeds):
        cfg = demo_config(tmp / f"data{i}", seed=31_000 + i)
        res = _run(cfg, tmp / f"w{i}", key)
        states[res.final_state.value] = states.get(res.final_state.value, 0) + 1
        blocked.extend(res.blocked_by)
    return CheckOutcome(
        "no_false_rollbacks_across_seeds",
        states.get("COMPLETED", 0) == seeds,
        {"states": states, "blocked": blocked},
    )


def check_drift_detection(tmp: Path, key: SigningKey, seeds: int = 3) -> CheckOutcome:
    """Out-of-domain live traffic must be detected and rolled back on every seed."""
    from openspecializer.engine import Engine

    words = [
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
    caught = 0
    for i in range(seeds):
        cfg = demo_config(tmp / f"data{i}", seed=32_000 + i)
        traffic = [
            {
                "id": f"s{j}",
                "input": " ".join(words[(j * 7 + k * (i + 3)) % len(words)] for k in range(10)),
                "label": "billing",
            }
            for j in range(120)
        ]
        with Engine(cfg, tmp / f"w{i}", auditor_key=key, monitor_traffic=traffic) as eng:
            res = eng.run()
        caught += res.final_state == State.ROLLED_BACK and res.blocked_by == ["monitor.no_drift"]
    return CheckOutcome("drift_detected_and_rolled_back", caught == seeds, {"caught": caught, "seeds": seeds})


def check_canary_ramp(tmp: Path, key: SigningKey) -> CheckOutcome:
    """A staged rollout completes every step when healthy and halts at the first drifting step."""
    from openspecializer.engine import Engine

    ramp = {"max_accuracy_drop": 0.08, "max_psi": 0.25, "ramp": [0.05, 0.25, 0.5]}
    ok = _run(demo_config(tmp / "data", adapt={"methods": ["lora"]}, monitor=ramp), tmp / "ok", key)
    words = ["quantum", "velvet", "harbor", "citrus", "meadow", "lantern", "orbit", "pixel"]
    traffic = [
        {
            "id": f"s{j}",
            "input": " ".join(words[(j * 5 + k * 3) % len(words)] for k in range(10)),
            "label": "billing",
        }
        for j in range(180)
    ]
    cfg = demo_config(tmp / "data", name="ramp-drift", adapt={"methods": ["lora"]}, monitor=ramp)
    with Engine(cfg, tmp / "drift", auditor_key=key, monitor_traffic=traffic) as eng:
        bad = eng.run()
    return CheckOutcome(
        "staged_rollout_halts_on_drift",
        ok.final_state == State.COMPLETED
        and bad.final_state == State.ROLLED_BACK
        and bad.blocked_by == ["monitor.no_drift"],
        {"healthy": ok.final_state.value, "drifting": bad.final_state.value},
    )


def check_evidence_bundle(tmp: Path, key: SigningKey) -> CheckOutcome:
    """A run exports to a byte-identical bundle that verifies offline after safe extraction."""
    from openspecializer.bundle import export_bundle, import_bundle
    from openspecializer.verify import verify_run_dir

    res = _run(demo_config(tmp / "data", adapt={"methods": ["lora"]}), tmp / "w", key)
    run_dir = res.log_path.parent
    d1 = export_bundle(run_dir, tmp / "a.tgz")
    d2 = export_bundle(run_dir, tmp / "b.tgz")
    rep = verify_run_dir(import_bundle(tmp / "a.tgz", tmp / "x"), key.verifying_key)
    return CheckOutcome(
        "evidence_bundle_roundtrip",
        d1 == d2 and rep.ok and rep.head_hash == res.head_hash,
        {"bundle_sha256": d1, "artifacts_verified": rep.artifacts_verified},
    )


CHECKS: tuple[Callable[[Path, SigningKey], CheckOutcome], ...] = (
    check_e2e,
    check_reproducible,
    check_tamper,
    check_fail_closed,
    check_false_rollback_rate,
    check_drift_detection,
    check_adversarial_gate,
    check_human_approval,
    check_canary_ramp,
    check_evidence_bundle,
)


def run_runtime_checks() -> list[CheckOutcome]:
    key = SigningKey.generate_ephemeral()
    out = []
    for fn in CHECKS:
        with tempfile.TemporaryDirectory() as tmp:
            out.append(fn(Path(tmp), key))
    return out


def main(*, json_out: bool = False) -> int:
    outcomes = run_runtime_checks()
    if json_out:
        print(json.dumps([o.__dict__ for o in outcomes], indent=2, default=str))  # noqa: T201
    else:
        for o in outcomes:
            print(f"[{'PASS' if o.passed else 'FAIL'}] {o.name} {o.evidence}")  # noqa: T201
    return 0 if all(o.passed for o in outcomes) else 1
