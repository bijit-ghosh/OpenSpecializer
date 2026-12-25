"""Quickstart: specialise a model, explain the decision, write a model card and an attestation.

python examples/quickstart.py [OUT_DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

from openspecializer.attest import attest, verify_envelope
from openspecializer.core.signing import SigningKey
from openspecializer.engine import Engine
from openspecializer.ops import explain_run
from openspecializer.readiness import demo_config
from openspecializer.report import build_report, render_markdown


def main(out: Path) -> int:
    cfg = demo_config(out / "data")  # synthetic support-ticket data with injected defects
    auditor = SigningKey.generate_ephemeral()  # production: SigningKey.from_env()
    with Engine(cfg, out / "runs", auditor_key=auditor) as engine:
        result = engine.run()
        run_dir = engine.workdir
    print(f"{result.run_id}: {result.final_state}")
    print(explain_run(run_dir)["summary"])
    (out / "MODEL_CARD.md").write_text(render_markdown(build_report(run_dir)))
    release = SigningKey.generate_ephemeral()
    envelope = attest(run_dir, release)
    statement = verify_envelope(envelope, [release.verifying_key])
    print(f"attested {len(statement['subject'])} artifacts; promoted={statement['predicate']['promoted']}")
    return 0 if result.promoted else 2


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "example-out")))
