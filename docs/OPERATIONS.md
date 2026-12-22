# Operations runbook

## Auditor key management

```bash
openspecializer keygen --out /secure/auditor.pem     # 0600, refuses to overwrite
export OPENSPECIALIZER_AUDITOR_KEY_PATH=/secure/auditor.pem
```

* Production: store the key in a KMS or HSM and mount it read-only into the Auditor's process only (see `Dockerfile`).
* Publish the `public_key_hex` printed by `keygen`; verifiers pin it (`openspecializer verify --pubkey`).
* Rotation: generate a new key and record the new key id. Old runs stay verifiable with the old public key.
* Without a key the engine refuses to start (`ConfigError ... fail-closed`). `--ephemeral-key` is for development.

## Running

```bash
openspecializer run --config configs/<domain>.yaml --workdir /var/lib/openspecializer/runs
# exit codes: 0 COMPLETED (or checkpointed), 2 ROLLED_BACK (gate blocked), 3 FAILED,
#             5 awaiting human approval (see docs/GOVERNANCE.md), 1 error
```

Checkpoint/resume: re-run the same command after a crash. The engine re-validates the log chain and continues
from the last committed state. `--max-steps N` stops after N stages, which is useful for staged approvals.

## Reading a blocked run

```bash
jq '.body.checks[] | select(.passed == false)' runs/<run_id>/verdicts/*.json
```

Each failed check carries `observed` values and `threshold`s. The `blocked_by` field of the run output lists
failing check names.

## Model cards, approvals and the registry

```bash
openspecializer report runs/<run_id> --out runs/<run_id>/MODEL_CARD.md     # refuses unverifiable runs
openspecializer approve runs/<run_id> --key approver.pem [--reject]          # when exit code was 5
openspecializer registry register runs/<run_id> --registry registry.jsonl --auditor-pubkey <hex>
openspecializer registry rollback <tenant>/<domain>/<task> --registry registry.jsonl --reason "<incident>"
```

See [GOVERNANCE.md](GOVERNANCE.md) for details.

## Rollback and kill switch

* Automatic: any BLOCK after adaptation, or a failure once promotion started, transitions to `ROLLED_BACK`, and the
  log records the champion bindings to restore.
* Manual, instant: `Router.kill()` pins all traffic to the champion and sets the canary weight to 0. Wire it to your
  incident tooling.
* Then fix forward with a new run. Configs are immutable, so the fix gets a new run id.

## Observability

Point `OTelSink` at your collector (configure the OpenTelemetry SDK with an OTLP exporter) and filter by
`openspecializer.run_id`, `openspecializer.tenant`, `openspecializer.domain` and `openspecializer.artifact_version`.
Suggested alerts: any `verdict` with `decision=BLOCK`, any `error` event, `drift` with `psi` near `max_psi`, and stage
`cost_usd` near budget.

## Production readiness and release

```bash
python scripts/production_readiness.py --json readiness-report.json
```

The scorecard gates are: required files and docs, lint and format, strict typing, security scan, tests with at
least 90% coverage, end-to-end promotion with significance, bit-for-bit reproducibility, tamper detection,
fail-closed behavior, no false rollbacks across 8 independent seeds, drift detection with rollback, blocking an
injectable candidate, and the human-approval quorum flow. CI runs it on every push. Tagging `v*` on `main` runs it again, builds the wheel and the
container, and attaches the report. Promote a tag only when the scorecard is green.
