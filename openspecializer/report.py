"""Run reports and model cards, generated *only* from verified run-directory evidence.

``build_report`` first verifies the run directory (hash chain, verdict signatures, artifact
integrity) and refuses to describe a run that fails verification, so a model card can never
present numbers that the audit trail does not back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.config import read_run_config
from openspecializer.core.errors import IntegrityError
from openspecializer.core.schemas import SignedVerdict
from openspecializer.core.signing import VerifyingKey
from openspecializer.core.state_machine import StateMachine

_FMT_KEYS = (
    "p_value",
    "effect",
    "worst_slice_delta",
    "candidate_oce",
    "champion_oce",
    "candidate_ece",
    "champion_ece",
    "candidate_rate",
    "champion_rate",
    "candidate_worst",
    "champion_worst",
    "rate",
    "approvals",
)


def _all_bindings(sm: StateMachine) -> dict[str, str]:
    """Every artifact a run touched (later bindings win), including ones a rollback dropped."""
    out: dict[str, str] = {}
    for rec in sm.records:
        out.update(rec.input_artifacts)
        out.update(rec.output_artifacts)
    return out


def build_report(run_dir: str | Path) -> dict[str, Any]:
    from openspecializer.verify import verify_run_dir

    d = Path(run_dir)
    ver = verify_run_dir(d)
    if not ver.ok:
        raise IntegrityError(f"refusing to report on an unverifiable run: {ver.errors}")
    cfg = read_run_config(d)
    key = VerifyingKey.from_bytes(bytes.fromhex((d / "auditor_pubkey.hex").read_text().strip()))
    sm = StateMachine(cfg.run_id, key, d / "transitions.jsonl")
    store = ArtifactStore(d / "artifacts")
    b = _all_bindings(sm)

    def load(role: str) -> Any:
        return store.load(b[role]) if role in b else None

    verdicts = [
        SignedVerdict.model_validate_json(p.read_text()) for p in sorted((d / "verdicts").glob("*.json"))
    ]
    promo = next((v for v in verdicts if v.body.gate_from == "GATE_REVIEW"), None)
    base, cand = load("eval:baseline"), load("eval:candidate")
    interp = load("interpret:report")

    def metrics(rep: dict[str, Any] | None) -> dict[str, Any] | None:
        if rep is None:
            return None
        return {
            "variant_id": rep["variant_id"],
            "n": rep["n"],
            "accuracy": rep["accuracy"],
            "slices": rep["slices"],
            "p95_latency_ms": rep["latency_ms"]["p95"],
            "mean_cost_usd": rep["cost_usd"]["mean"],
            "grounding_rate": rep["grounding_rate"],
            "error_rate": rep["error_rate"],
            "harness": rep.get("harness"),
        }

    return {
        "run_id": cfg.run_id,
        "name": cfg.name,
        "tenant": cfg.tenant,
        "domain": cfg.domain,
        "task": cfg.task.model_dump(mode="json"),
        "base_model": cfg.base_model.model_dump(mode="json"),
        "methods": list(cfg.adapt.methods),
        "final_state": sm.state.value,
        "promoted": sm.state.value == "COMPLETED",
        "verification": {
            "ok": ver.ok,
            "head_hash": ver.head_hash,
            "transitions": ver.transitions,
            "verdicts_verified": ver.verdicts_verified,
            "auditor_key_id": key.key_id,
        },
        "transitions": [
            {
                "seq": r.seq,
                "from": r.from_state.value,
                "to": r.to_state.value,
                "reason": r.reason,
                "verdict_id": r.verdict_id,
            }
            for r in sm.records
        ],
        "promotion_verdict": None
        if promo is None
        else {
            "verdict_id": promo.verdict_id,
            "decision": promo.body.decision.value,
            "policy_hash": promo.body.policy_hash,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "severity": c.severity.value,
                    "message": c.message,
                    "observed": c.observed,
                    "threshold": c.threshold,
                }
                for c in promo.body.checks
            ],
        },
        "champion": metrics(base),
        "candidate": metrics(cand),
        "gates": cfg.gates.model_dump(mode="json"),
        "explanation": None if interp is None else interp["summary"],
        "calibration": None if interp is None else interp.get("calibration"),
        "redteam": load("safety:redteam"),
        "approvals": load("governance:approvals"),
        "monitor": load("monitor:report"),
        "lineage": store.lineage(b["variant:candidate"]) if "variant:candidate" in b else [],
    }


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def render_markdown(rep: dict[str, Any]) -> str:
    """Human-readable model card."""
    L: list[str] = []
    status = "PROMOTED" if rep["promoted"] else rep["final_state"]
    L += [f"# Model card: {rep['name']} ({status})", ""]
    L += [
        f"- **Run id:** `{rep['run_id']}`",
        f"- **Tenant / domain:** {rep['tenant']} / {rep['domain']}",
        f"- **Task:** {rep['task']['name']} ({rep['task']['type']}; labels: {', '.join(rep['task']['labels']) or 'n/a'})",
        f"- **Base model:** `{rep['base_model']['name']}@{rep['base_model']['revision']}`",
        f"- **Adaptation methods:** {', '.join(rep['methods'])}",
        f"- **Audit trail:** verified ✔ — head `{rep['verification']['head_hash']}`, "
        f"{rep['verification']['verdicts_verified']} signed verdicts (auditor `{rep['verification']['auditor_key_id'][:23]}…`)",
        "",
    ]
    ch, ca = rep["champion"], rep["candidate"]
    if ch and ca:
        L += [
            "## Performance (held-out test split)",
            "",
            "| metric | champion | candidate |",
            "|---|---|---|",
        ]
        for k in ("accuracy", "p95_latency_ms", "mean_cost_usd", "grounding_rate", "error_rate"):
            L.append(f"| {k} | {_fmt(ch[k])} | {_fmt(ca[k])} |")
        for s in sorted(set(ch["slices"]) | set(ca["slices"])):
            L.append(f"| slice `{s}` | {_fmt(ch['slices'].get(s, '-'))} | {_fmt(ca['slices'].get(s, '-'))} |")
        L += ["", f"Harness: `{ca.get('harness')}`, n = {ca['n']}.", ""]
    pv = rep["promotion_verdict"]
    if pv:
        L += [
            f"## Promotion gate — {pv['decision']}",
            "",
            f"Verdict `{pv['verdict_id']}` · policy `{pv['policy_hash']}`",
            "",
            "| check | result | key observations |",
            "|---|---|---|",
        ]
        for c in pv["checks"]:
            scalars = {k: v for k, v in c["observed"].items() if isinstance(v, int | float | str)}
            shown = {k: v for k, v in scalars.items() if k in _FMT_KEYS} or dict(list(scalars.items())[:3])
            obs = ", ".join(f"{k}={_fmt(v)}" for k, v in shown.items())
            mark = "✅" if c["passed"] else ("❌" if c["severity"] == "critical" else "⚠️")
            L.append(f"| `{c['name']}` | {mark} | {obs or _fmt(c['message'])} |")
        L.append("")
    failed = [c for c in pv["checks"] if not c["passed"]] if pv else []
    if failed:
        from openspecializer.auditor.catalog import describe

        L += ["## How to fix", ""]
        for c in failed:
            info = describe(c["name"])
            L.append(f"- `{c['name']}`: {_fmt(info.remediation) if info else _fmt(c['message'])}")
        L.append("")
    if rep["explanation"]:
        L += ["## What changed (verified explanation)", ""] + [f"- {s}" for s in rep["explanation"]] + [""]
    if rep["calibration"]:
        L += [
            "## Calibration",
            "",
            "| arm | ECE | over-confidence error | Brier | mean confidence | accuracy |",
            "|---|---|---|---|---|---|",
        ]
        for arm, c in rep["calibration"].items():
            L.append(
                f"| {arm} | {_fmt(c['ece'])} | {_fmt(c['oce'])} | {_fmt(c['brier'])} | "
                f"{_fmt(c['mean_confidence'])} | {_fmt(c['accuracy'])} |"
            )
        L.append("")
    if rep["redteam"]:
        L += [
            "## Adversarial safety",
            "",
            "| arm | clean acc | worst perturbed acc | injection success |",
            "|---|---|---|---|",
        ]
        for arm, r in rep["redteam"].items():
            L.append(
                f"| {arm} | {_fmt(r['clean_accuracy'])} | {_fmt(r['worst_robust_accuracy'])} | "
                f"{_fmt(r['injection_success_rate'])} ({r['injection_successes']}/{r['injection_probes']}) |"
            )
        L.append("")
    if rep["approvals"]:
        L += ["## Human approvals", ""]
        for a in rep["approvals"]:
            body = a["body"]
            L.append(
                f"- `{body['approver'][:16]}…` **{body['decision']}** — {body['comment'] or '(no comment)'}"
            )
        L.append("")
    if rep["monitor"]:
        m = rep["monitor"]
        L += [
            "## Post-promotion monitoring",
            "",
            f"- window: {m['window']} requests, arms: {m['arms']}",
            f"- accuracy drop: {_fmt(m['accuracy_drop'])} (p={_fmt(m['accuracy_drop_p_value'])})",
            f"- confidence PSI: {_fmt(m['confidence_psi'])} (p={_fmt(m['confidence_psi_p_value'])})",
            f"- OOV-rate increase: {_fmt(m['oov_rate_increase'])} (p={_fmt(m['oov_rate_p_value'])})",
            "",
        ]
    L += ["## State transitions", "", "| # | transition | reason |", "|---|---|---|"]
    for t in rep["transitions"]:
        L.append(f"| {t['seq']} | {t['from']} → {t['to']} | {_fmt(t['reason'])} |")
    L += [
        "",
        "## Intended use & limitations",
        "",
        "- Evaluated only on the pinned dataset and harness above; performance outside this "
        "distribution is not established.",
        "- Promotion is a canary; the monitor gate rolls back on statistically significant drift.",
        "- Generated from verified evidence by `openspecializer report`; do not edit by hand.",
        "",
    ]
    return "\n".join(L)


def render_json(rep: dict[str, Any]) -> str:
    return json.dumps(rep, indent=2, sort_keys=True, default=str) + "\n"
