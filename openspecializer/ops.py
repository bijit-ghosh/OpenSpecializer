"""Operator tooling behind the CLI: dry-run planning, run status, run diffs, Prometheus metrics
and the continuous-specialization cycle. Read-only except :func:`cycle`, which runs the engine
and appends to the registry exactly as the individual commands would."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from openspecializer.core.config import read_run_config
from openspecializer.core.errors import OpenSpecializerError
from openspecializer.core.schemas import RunConfig, SignedVerdict
from openspecializer.core.signing import SigningKey, VerifyingKey
from openspecializer.core.state_machine import StateMachine
from openspecializer.core.states import TERMINAL_STATES, State


def _data_problems(cfg: RunConfig, base_dir: Path) -> tuple[list[str], dict[str, Any]]:
    """Pre-flight the dataset files the run will read (same resolution as the engine)."""
    from openspecializer.core.hashing import dataset_hash
    from openspecializer.data.hygiene import load_jsonl

    problems: list[str] = []
    info: dict[str, Any] = {}
    ds = cfg.dataset
    for role, rel in (("dataset", ds.path), ("golden", ds.golden_path), ("must_pass", ds.must_pass_path)):
        if rel is None:
            continue
        p = Path(rel) if Path(rel).is_absolute() else base_dir / rel
        if not p.is_file():
            problems.append(f"{role} file not found: {p}")
            continue
        try:
            rows = load_jsonl(p)
        except OpenSpecializerError as exc:
            problems.append(f"{role} file is malformed: {exc}")
            continue
        info[role] = {"path": str(p), "records": len(rows)}
        if not rows:
            problems.append(f"{role} file is empty: {p}")
        if role == "dataset" and rows:
            actual = dataset_hash(rows)
            info[role]["sha256"] = actual
            if ds.expected_sha256 is not None and actual != ds.expected_sha256:
                problems.append(f"dataset hash {actual} != pinned expected_sha256 (ingest gate would BLOCK)")
    return problems, info


def plan_summary(cfg: RunConfig, base_dir: str | Path | None = None) -> dict[str, Any]:
    """What a run *would* do, without executing anything: config lint, data pre-flight and
    budget totals. ``base_dir`` resolves relative data paths exactly as ``run`` does."""
    from openspecializer.engine import plan
    from openspecializer.policy import get_check

    path = plan(cfg)
    budgets = [cfg.budgets[s] for s in path if s not in TERMINAL_STATES]
    unknown = [n for n in cfg.gates.custom_checks if get_check(n) is None]
    problems = [f"unknown policy check {n!r} (would BLOCK promotion)" for n in unknown]
    if cfg.governance.quorum == 0 and cfg.governance.approvers:
        problems.append("approvers configured but quorum is 0 (approvals will not be required)")
    data_problems, data = _data_problems(cfg, Path(base_dir) if base_dir is not None else Path.cwd())
    problems += data_problems
    return {
        "run_id": cfg.run_id,
        "config_hash": cfg.config_hash,
        "path": [s.value for s in path],
        "audited_gates": len(path) - 1,
        "budget_totals": {
            "max_cost_usd": sum(b.max_cost_usd for b in budgets),
            "max_tokens": sum(b.max_tokens for b in budgets),
            "max_wall_seconds": sum(b.max_wall_seconds for b in budgets),
            "max_attempts": sum(b.max_retries + 1 for b in budgets),
        },
        "promotion": {
            "test": cfg.gates.test,
            "alpha": cfg.gates.alpha,
            "min_effect_size": cfg.gates.min_effect_size,
            "redteam": cfg.gates.redteam,
            "fairness_field": cfg.gates.fairness_field,
            "custom_checks": list(cfg.gates.custom_checks),
            "human_quorum": f"{cfg.governance.quorum}-of-{len(cfg.governance.approvers)}",
        },
        "rollout": {
            "canary_weight": cfg.routing.canary_weight,
            "ramp": list(cfg.monitor.ramp) or [cfg.routing.canary_weight],
        },
        "data": data,
        "problems": problems,
    }


def _load(run_dir: Path) -> tuple[RunConfig, StateMachine]:
    cfg = read_run_config(run_dir)
    key = VerifyingKey.from_bytes(bytes.fromhex((run_dir / "auditor_pubkey.hex").read_text().strip()))
    return cfg, StateMachine(cfg.run_id, key, run_dir / "transitions.jsonl")


def _verdicts(run_dir: Path) -> list[SignedVerdict]:
    vd = run_dir / "verdicts"
    return (
        [SignedVerdict.model_validate_json(p.read_text()) for p in sorted(vd.glob("*.json"))]
        if vd.exists()
        else []
    )


def run_status(run_dir: str | Path) -> dict[str, Any]:
    from openspecializer.governance import APPROVALS_DIR, REQUEST_FILE

    d = Path(run_dir)
    cfg, sm = _load(d)
    last = sm.records[-1] if sm.records else None
    verdicts = _verdicts(d)
    blocked = next((v for v in reversed(verdicts) if not v.passed), None)
    req = d / APPROVALS_DIR / REQUEST_FILE
    awaiting = sm.state == State.GATE_REVIEW and req.exists()
    return {
        "run_id": cfg.run_id,
        "state": sm.state.value,
        "terminal": sm.terminal,
        "transitions": len(sm.records),
        "head_hash": sm.head_hash,
        "last_transition": None if last is None else f"{last.from_state}->{last.to_state}: {last.reason}",
        "awaiting_approval": awaiting,
        "approval_request": json.loads(req.read_text())["tally"] if awaiting else None,
        "blocked_by": [] if blocked is None else [c.name for c in blocked.body.checks if not c.passed],
    }


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: obj}


def diff_runs(a: str | Path, b: str | Path) -> dict[str, Any]:
    """Config and outcome differences between two run directories."""
    from openspecializer.core.artifacts import ArtifactStore
    from openspecializer.report import _all_bindings

    out: dict[str, Any] = {}
    flat = []
    outcome: list[dict[str, Any]] = []
    for d in (Path(a), Path(b)):
        cfg, sm = _load(d)
        flat.append(_flatten(json.loads(cfg.model_dump_json())))
        bind = _all_bindings(sm)
        store = ArtifactStore(d / "artifacts")
        cand = store.load(bind["eval:candidate"]) if "eval:candidate" in bind else None
        base = store.load(bind["eval:baseline"]) if "eval:baseline" in bind else None
        promo = next((v for v in _verdicts(d) if v.body.gate_from == State.GATE_REVIEW), None)
        outcome.append(
            {
                "run_id": cfg.run_id,
                "final_state": sm.state.value,
                "champion_accuracy": None if base is None else base["accuracy"],
                "candidate_accuracy": None if cand is None else cand["accuracy"],
                "failed_promotion_checks": []
                if promo is None
                else [c.name for c in promo.body.checks if not c.passed],
            }
        )
    keys = sorted(set(flat[0]) | set(flat[1]))
    out["config"] = {
        k: {"a": flat[0].get(k), "b": flat[1].get(k)} for k in keys if flat[0].get(k) != flat[1].get(k)
    }
    out["a"], out["b"] = outcome
    ca, cb = outcome[0]["candidate_accuracy"], outcome[1]["candidate_accuracy"]
    out["candidate_accuracy_delta"] = None if ca is None or cb is None else cb - ca
    return out


_LABEL_RE = re.compile(r'["\\\n]')


def _lbl(v: object) -> str:
    return _LABEL_RE.sub(lambda m: {'"': '\\"', "\\": "\\\\", "\n": "\\n"}[m.group(0)], str(v))


def prometheus_metrics(run_dir: str | Path) -> str:
    """Prometheus text exposition (v0.0.4) for one run: state, gate checks, stage spend."""
    d = Path(run_dir)
    cfg, sm = _load(d)
    base = f'run_id="{_lbl(cfg.run_id)}",tenant="{_lbl(cfg.tenant)}",domain="{_lbl(cfg.domain)}"'
    lines = [
        "# HELP openspecializer_run_state Current state of the run (1 for the current state).",
        "# TYPE openspecializer_run_state gauge",
        f'openspecializer_run_state{{{base},state="{sm.state.value}"}} 1',
        "# HELP openspecializer_transitions_total Committed state transitions.",
        "# TYPE openspecializer_transitions_total counter",
        f"openspecializer_transitions_total{{{base}}} {len(sm.records)}",
        "# HELP openspecializer_gate_check_passed Auditor check outcome (1 pass, 0 fail).",
        "# TYPE openspecializer_gate_check_passed gauge",
    ]
    for v in _verdicts(d):
        gate = f"{v.body.gate_from}->{v.body.gate_to}"
        for c in v.body.checks:
            lines.append(
                f'openspecializer_gate_check_passed{{{base},gate="{gate}",check="{_lbl(c.name)}",'
                f'severity="{c.severity.value}"}} {int(c.passed)}'
            )
    tel = d / "telemetry.jsonl"
    stage: dict[str, dict[str, float]] = {}
    if tel.exists():
        for line in tel.read_text().splitlines():
            e = json.loads(line)
            if e["kind"] == "stage_metrics" and e.get("state"):
                stage[e["state"]] = e["metrics"]
    for metric, help_ in (
        ("cost_usd", "Spend per stage (last attempt)."),
        ("tokens", "Tokens per stage (last attempt)."),
        ("wall_seconds", "Wall-clock seconds per stage (last attempt)."),
    ):
        lines += [
            f"# HELP openspecializer_stage_{metric} {help_}",
            f"# TYPE openspecializer_stage_{metric} gauge",
        ]
        lines += [
            f'openspecializer_stage_{metric}{{{base},stage="{s}"}} {m.get(metric, 0.0)}'
            for s, m in sorted(stage.items())
        ]
    return "\n".join(lines) + "\n"


def cycle(
    cfg: RunConfig,
    workdir: str | Path,
    registry_path: str | Path,
    auditor_key: SigningKey,
    *,
    base_dir: str | Path = ".",
) -> dict[str, Any]:
    """One continuous-specialization cycle: specialise against the registry champion and, if
    the run completes (all gates incl. monitoring passed), register the new champion."""
    from openspecializer.engine import Engine
    from openspecializer.registry import Registry, registry_key

    reg = Registry(registry_path)
    key = registry_key(cfg)
    champion = reg.champion(key)
    with Engine(cfg, workdir, auditor_key=auditor_key, base_dir=base_dir, champion=champion) as eng:
        res = eng.run()
        run_dir = eng.workdir
    entry = None
    if res.final_state == State.COMPLETED:
        entry = reg.register(run_dir, auditor_key.verifying_key)
    return {
        "run_id": res.run_id,
        "final_state": res.final_state.value,
        "awaiting_approval": res.awaiting_approval,
        "blocked_by": res.blocked_by,
        "previous_champion": None if champion is None else champion.variant_id,
        "registered": None if entry is None else {"seq": entry.seq, "variant_id": entry.variant_id},
        "run_dir": str(run_dir),
    }


def explain_run(run_dir: str | Path) -> dict[str, Any]:
    """Why a run is where it is: every failed or warning check, with the catalog's remediation."""
    from openspecializer.auditor.catalog import describe

    d = Path(run_dir)
    cfg, sm = _load(d)
    findings: list[dict[str, Any]] = []
    for v in _verdicts(d):
        for c in v.body.checks:
            if c.passed:
                continue
            info = describe(c.name)
            findings.append(
                {
                    "gate": f"{v.body.gate_from}->{v.body.gate_to}",
                    "check": c.name,
                    "blocking": c.severity.value == "critical",
                    "message": c.message,
                    "observed": c.observed,
                    "threshold": c.threshold,
                    "verifies": None if info is None else info.verifies,
                    "remediation": None if info is None else info.remediation,
                    "verdict_id": v.verdict_id,
                }
            )
    blocking = [f for f in findings if f["blocking"]]
    if sm.state == State.COMPLETED:
        summary = "promoted: every gate passed" + (f" ({len(findings)} warning(s))" if findings else "")
    elif blocking:
        summary = f"{sm.state.value}: blocked by {', '.join(sorted({str(f['check']) for f in blocking}))}"
    else:
        summary = f"{sm.state.value}: {sm.records[-1].reason if sm.records else 'not started'}"
    return {"run_id": cfg.run_id, "state": sm.state.value, "summary": summary, "findings": findings}
