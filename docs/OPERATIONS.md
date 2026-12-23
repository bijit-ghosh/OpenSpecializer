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

## Day-2 commands

```bash
openspecializer plan --config cfg.yaml         # dry run: path, gates, budget totals; exit 1 on config problems
openspecializer status runs/<run_id>           # state, last transition, pending approvals, blocking checks
openspecializer diff runs/<a> runs/<b>         # config and outcome differences between two runs
openspecializer metrics runs/<run_id> --out /var/lib/node_exporter/textfile/os.prom   # Prometheus
openspecializer bundle runs/<run_id> --out evidence.tgz    # deterministic, verifiable evidence bundle
openspecializer verify evidence.tgz --pubkey <hex>         # verify a bundle offline (safe extraction)
openspecializer cycle --config cfg.yaml --registry registry.jsonl --key auditor.pem  # continuous loop step
openspecializer power --effect 0.03 --discordance 0.1 --n 500   # how big must the test split be?
openspecializer cascade runs/<run_id> --max-accuracy-loss 0.01  # cost-optimal escalation threshold
```

`cycle` is the unit to schedule (cron, Airflow, Argo): it specialises against the registry's current champion and
registers the result only if every gate, monitoring included, passed. Exit codes are those of `run`.

## Staged rollout (canary ramp)

```yaml
routing: {canary_weight: 0.05}
monitor: {ramp: [0.05, 0.25, 0.5]}    # first step must equal routing.canary_weight
```

The monitoring window is split into consecutive steps served at increasing canary weights. Sticky bucketing keeps
every canary user on the candidate as the weight grows. Each step is judged with the same drift rule as the
Auditor (material **and** significant, Bonferroni over 3 tests × steps). The ramp halts at the first alarm and the
run rolls back; the Auditor re-judges every executed step and refuses an incomplete ramp.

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
injectable candidate, the human-approval quorum flow, a staged rollout that halts on drift, and a byte-identical
evidence-bundle roundtrip. Releases also run `pip-audit` and attach a CycloneDX SBOM and `SHA256SUMS`; CI runs the
dependency audit on every push. CI runs it on every push. Tagging `v*` on `main` runs it again, builds the wheel and the
container, and attaches the report. Promote a tag only when the scorecard is green.
