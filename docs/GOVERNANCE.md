# Governance: human approvals, policy as code, model cards and the champion registry

The Auditor makes promotion *verifiable*. The features on this page make it *governable*: they let an organisation
put people in the loop, encode its own rules, publish evidence-backed model cards, and keep a tamper-evident record
of which variant serves each domain.

## Human-in-the-loop approvals (k-of-n, signed)

```yaml
governance:
  approvers:            # raw Ed25519 public keys (hex), from `openspecializer keygen`
    - 3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29
    - 8a88e3dd7409f195fd52db2d3cba5d72ca6709bf1d94121bf3748801b40f6f5c
  quorum: 2
```

* The approver set and quorum are part of the config, so they are hashed into the run id. Nobody can add an approver
  or lower the quorum after a run starts.
* After `GATE_REVIEW` has prepared all evidence, the engine **pauses** before the promotion gate and writes
  `runs/<run_id>/approvals/REQUEST.json`. The request holds the exact candidate artifact id, accuracies, red-team
  results and the verified explanation. `openspecializer run` exits with code **5** (`awaiting_approval`).
* Each approver signs one exact `(run_id, candidate artifact id, gate)` triple:

  ```bash
  openspecializer approve runs/<run_id> --key alice.pem --comment "reviewed broken ids 112, 845"
  openspecializer approve runs/<run_id> --key bob.pem --reject --comment "escalate slice too thin"
  ```

* Re-running the same `openspecializer run` command resumes. The approvals become a gate artifact
  (`governance:approvals`), and the Auditor verifies every signature itself (`governance.human_approval`):
  * an approval from an unknown key, for another run or for a different candidate is reported as invalid and never
    counted;
  * one vote per approver;
  * **any valid rejection is a veto**: the gate blocks and the run is `ROLLED_BACK`;
  * otherwise, promotion needs `quorum` distinct valid approvals.
* Approvals are run *inputs*: `openspecializer replay` carries them over, so a governed run still replays
  bit-for-bit.

## Must-pass regression suite

Some cases must never break, whatever the average says: the escalation that went wrong last quarter, a
regulator's example, a VIP customer's phrasing. List them in a JSONL file (`id`, input, label) and point the
config at it:

```yaml
dataset:
  must_pass_path: data/must_pass.jsonl
gates:
  must_pass_mode: all          # or no_regression: only cases the champion already passes must keep passing
```

The Auditor re-runs the suite on the candidate (and, for `no_regression`, the champion) and blocks on any failing
id (`promotion.must_pass`). The suite is held out exactly like the golden set: hygiene removes contaminated training
records and the Auditor's leakage check covers it. An empty, malformed or duplicate-id suite fails the run at
INGEST. A configured suite with no evidence at the gate fails closed. The file's path is in the hashed config;
review changes to its contents like code.

## Policy as code

Organisation-specific promotion rules are plain Python functions registered under a dotted name and selected in the
(hashed) config:

```python
from openspecializer.policy import PromotionView, register_check, result


@register_check("acme.no_escalate_regression")
def no_escalate_regression(v: PromotionView):
    r = v.recall("escalate")  # computed from the Auditor's own re-evaluation
    return result(
        "acme.no_escalate_regression",
        r["candidate"] >= r["champion"],
        candidate=r["candidate"],
        champion=r["champion"],
    )
```

```yaml
gates:
  custom_checks: [policy.per_label_recall, policy.no_new_errors, acme.no_escalate_regression]
```

* Checks receive a read-only `PromotionView` holding the Auditor's **recomputed** champion and candidate results and
  the test split, never the pipeline's reported numbers.
* An unknown name, an exception, or a return value that is not a `CheckResult` is a BLOCK (fail-closed).
* The resolved implementations (`module.qualname`) are folded into the Auditor's `policy_hash`, which is recorded in
  every verdict, so a changed implementation shows up in the audit trail.
* Built-ins: `policy.per_label_recall` (no label's recall drops by more than the slice budget),
  `policy.no_new_errors` (no more client/transport errors than the champion), and
  `policy.no_confidence_collapse` (the candidate's mean confidence stays at least half the champion's).

## Model cards from verified evidence

```bash
openspecializer report runs/<run_id>                 # Markdown model card
openspecializer report runs/<run_id> --format json   # machine-readable
```

The report **verifies the run directory first** (hash chain, verdict signatures, every artifact) and refuses to
describe a run that fails verification. A card therefore cannot show numbers that the audit trail does not back. It
covers champion and candidate metrics per slice, every promotion check with its observations, the verified
explanation, calibration, red-team results, human approvals, monitoring, the full transition history and the
candidate's lineage. Rolled-back runs are reported too, with the candidate evidence that was judged.

## Champion registry (continuous specialization)

```bash
openspecializer registry register runs/<run_id> --registry registry.jsonl --auditor-pubkey <hex>
openspecializer registry show --registry registry.jsonl
openspecializer run --config cfg.yaml --registry registry.jsonl     # specialise against the current champion
openspecializer registry rollback acme/support/triage --registry registry.jsonl --reason "INC-4412"
openspecializer registry verify --registry registry.jsonl
```

* **Append-only and hash-chained**, like the transition log; `verify` detects any edit.
* **Evidence-gated**: `register` re-verifies the run against a *pinned* auditor public key that you supply (never the
  key stored in the run directory), and requires `COMPLETED` with a PASS promotion verdict.
* **No stale overwrites**: a run must have been evaluated against the registry's *current* champion. A run that beat
  an older champion cannot replace a newer one.
* **Rollback is a new entry** that restores the previous champion and records why.
* Keys are `<tenant>/<domain>/<task>`. Concurrent writers are serialised with a file lock.
