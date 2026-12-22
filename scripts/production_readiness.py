#!/usr/bin/env python3
"""Production-readiness scorecard.

Runs every engineering and governance gate and exits non-zero unless *all* pass. CI runs this
on every push; a release may only be promoted when it is green.

    python scripts/production_readiness.py [--json readiness-report.json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "docs/ARCHITECTURE.md",
    "docs/DESIGN.md",
    "docs/OPERATIONS.md",
    "docs/HOW_IT_WORKS.md",
    "docs/READINESS.md",
    "docs/SAFETY.md",
    "docs/INTEGRATIONS.md",
    "docs/GOVERNANCE.md",
    "configs/support_triage.yaml",
    ".github/workflows/ci.yml",
    "Dockerfile",
    "openspecializer/py.typed",
]


@dataclass
class Gate:
    name: str
    category: str
    passed: bool
    seconds: float
    detail: str = ""
    evidence: dict[str, object] = field(default_factory=dict)


def _run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)  # noqa: S603
    return p.returncode, (p.stdout + p.stderr)[-4000:]


def tool_gate(name: str, category: str, cmd: list[str]) -> Gate:
    t = time.monotonic()
    rc, out = _run(cmd)
    return Gate(
        name, category, rc == 0, time.monotonic() - t, out.strip().splitlines()[-1] if out.strip() else ""
    )


def files_gate() -> Gate:
    missing = [f for f in REQUIRED_FILES if not (ROOT / f).exists()]
    return Gate(
        "required_files", "docs", not missing, 0.0, f"missing: {missing}" if missing else "all present"
    )


def runtime_gates() -> list[Gate]:
    sys.path.insert(0, str(ROOT))
    from openspecializer.readiness import run_runtime_checks

    t = time.monotonic()
    outcomes = run_runtime_checks()
    dt = time.monotonic() - t
    return [Gate(o.name, "governance", o.passed, dt / len(outcomes), "", dict(o.evidence)) for o in outcomes]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--skip-tests", action="store_true", help="skip pytest (when CI already ran it)")
    args = ap.parse_args()
    py = sys.executable
    gates: list[Gate] = [files_gate()]
    gates.append(tool_gate("lint", "quality", [py, "-m", "ruff", "check", "."]))
    gates.append(tool_gate("format", "quality", [py, "-m", "ruff", "format", "--check", "."]))
    gates.append(tool_gate("types_strict", "quality", [py, "-m", "mypy", "openspecializer"]))
    gates.append(
        tool_gate(
            "security_scan",
            "security",
            [py, "-m", "bandit", "-q", "-c", "pyproject.toml", "-r", "openspecializer", "-lll"],
        )
    )
    if not args.skip_tests:
        gates.append(
            tool_gate(
                "tests_and_coverage>=90%",
                "verification",
                [
                    py,
                    "-m",
                    "pytest",
                    "-q",
                    "--cov=openspecializer",
                    "--cov-fail-under=90",
                    "-p",
                    "no:cacheprovider",
                ],
            )
        )
    gates.extend(runtime_gates())
    width = max(len(g.name) for g in gates)
    for g in gates:
        print(
            f"[{'PASS' if g.passed else 'FAIL'}] {g.category:<12} {g.name:<{width}} {g.seconds:6.1f}s  {g.detail}"
        )
    passed = sum(g.passed for g in gates)
    print(
        f"\nproduction readiness: {passed}/{len(gates)} gates passed -> {'READY' if passed == len(gates) else 'NOT READY'}"
    )
    if args.json:
        args.json.write_text(json.dumps([asdict(g) for g in gates], indent=2, default=str))
    return 0 if passed == len(gates) else 1


if __name__ == "__main__":
    sys.exit(main())
