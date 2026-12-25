"""Bring your own metric and your own promotion rule.

* A custom scorer (case-insensitive match) wrapped as a pinned, versioned harness.
* An organisation policy check registered by name and selected in the (hashed) config.
* A must-pass regression suite of critical cases.

    python examples/custom_policy_and_harness.py [OUT_DIR]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from openspecializer.core.schemas import CheckResult
from openspecializer.core.signing import SigningKey
from openspecializer.engine import Engine
from openspecializer.harness import ScoredHarness
from openspecializer.modeling import Prediction
from openspecializer.policy import PromotionView, register_check, result
from openspecializer.readiness import demo_config


def casefold_match(pred: Prediction, record: dict[str, Any]) -> float:
    return 1.0 if pred.label.casefold() == str(record["label"]).casefold() else 0.0


@register_check("acme.escalations_never_missed_more")
def escalations(view: PromotionView) -> CheckResult:
    r = view.recall("escalate")
    ok = r["candidate"] >= r["champion"]
    return result("acme.escalations_never_missed_more", ok, candidate=r["candidate"], champion=r["champion"])


def main(out: Path) -> int:
    base = demo_config(out / "data")
    golden = [json.loads(x) for x in Path(base.dataset.golden_path or "").read_text().splitlines()]
    suite = out / "must_pass.jsonl"  # in practice: a reviewed, versioned file of critical cases
    suite.write_text("".join(json.dumps(r) + "\n" for r in golden[:5]))
    cfg = demo_config(
        out / "data",
        name="custom",
        dataset={**base.dataset.model_dump(), "must_pass_path": str(suite)},
        gates={
            **base.gates.model_dump(),
            "custom_checks": ["acme.escalations_never_missed_more", "policy.per_label_recall"],
            "must_pass_mode": "no_regression",
        },
    )
    harness = ScoredHarness(name="casefold_label_match", version="1", scorer=casefold_match)
    with Engine(cfg, out / "runs", auditor_key=SigningKey.generate_ephemeral(), harness=harness) as engine:
        res = engine.run()
    gate = next(v for v in res.verdicts if v.body.gate_from == "GATE_REVIEW")
    for c in gate.body.checks:
        if c.name.startswith(("acme.", "policy.", "promotion.must_pass")):
            print(f"{c.name}: {'PASS' if c.passed else 'FAIL'}")
    print(res.final_state)
    return 0 if res.promoted else 2


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "example-out")))
