# Operations runbook

## Auditor key management

```bash
openspecializer keygen --out /secure/auditor.pem     # 0600, refuses to overwrite
export OPENSPECIALIZER_AUDITOR_KEY_PATH=/secure/auditor.pem
```

* Production: store the key in a KMS or HSM and mount it read-only into the Auditor's process only (see `Dockerfile`).
* Publish the `public_key_hex` printed by `keygen`; verifiers pin it (`openspecializer verify --pubkey`).
* Rotation: generate a new key and keep the old public key in the trusted set. `verify --pubkey`, `verify-attestation
  --pubkey` and `registry register --auditor-pubkey` take a comma-separated list (`OLD_HEX,NEW_HEX`); each run is checked
  against the key recorded in it, which must be in the set. Drop the old key once no run you rely on still needs it.
* Without a key the engine refuses to start (`ConfigError ... fail-closed`). `--ephemeral-key` is for development.

## Before the first run: `doctor` and `plan`

```bash
openspecializer doctor --key /secure/auditor.pem --config configs/<domain>.yaml --workdir /var/lib/openspecializer/runs \
    --api-key-env MY_LLM_KEY        # repeatable; values are never printed
openspecializer plan --config configs/<domain>.yaml      # path, gates, budgets, data pre-flight
```

`doctor` checks the Python version, dependencies, an Ed25519 sign/verify/tamper self-test, and the auditor key. The
key must load, and it fails if group or others can read it: anyone who can read the key can forge verdicts. It also
checks that the workdir is writable, that there is free disk space, that the config is valid with its data files
present, whether the dataset hash is pinned, and that required credentials are set. Each problem is reported as
OK/WARN/FAIL with a one-line fix; any FAIL exits 1, so it can gate a deployment. It never contacts the network.

`plan` exits 1 on any problem, including a missing, empty or malformed dataset, golden or must-pass file, or a
dataset that would not match its pinned `expected_sha256`. It also prints the dataset's hash, ready to pin.

## Errors

Misuse never produces a traceback. A missing or malformed config is reported with its line and column, and every
invalid field is listed as `field.path: problem` (unknown fields get a *did you mean* suggestion). A missing,
unreadable, malformed or encrypted key file, a malformed public key, or a directory that is not a run each produce
one `error:` line and exit 1. Set `OPENSPECIALIZER_DEBUG=1` to get the full traceback instead. Ctrl-C exits 130.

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
openspecializer explain runs/<run_id>          # every BLOCK / WARN with observed values, limits and how to fix it
openspecializer explain runs/<run_id> --json
```

Remediation notes come from the check catalog, [docs/CHECKS.md](CHECKS.md); the model card adds a *How to fix*
section for any failed check. The raw evidence is in the signed verdicts:
`jq '.body.checks[] | select(.passed == false)' runs/<run_id>/verdicts/*.json`.

## Budgets are enforced in flight

Each stage's model calls go through a budget-checking proxy, so a stage that passes its wall-clock, cost or token
budget fails at the next call rather than after a whole evaluation pass. Against a slow remote endpoint this caps the
time and money a stuck stage can burn. The failure is a `BudgetExceededError`, retried under `max_retries` like any
other stage failure.

## Provenance attestations

`attest` turns a *verified* run into a signed [in-toto](https://in-toto.io) Statement in a
[DSSE](https://github.com/secure-systems-lab/dsse) envelope. Its subjects are the promoted artifacts (by SHA-256),
and its predicate holds the run id, config hash, transition-log head, auditor key id and the promotion verdict. A
deployer can check it without trusting the pipeline:

```bash
openspecializer keygen --out release.pem
openspecializer attest runs/<run_id> --key release.pem --out promotion.intoto.json
openspecializer verify-attestation promotion.intoto.json --pubkey <release_pub_hex> --require-promoted   # exit 6 if not promoted
openspecializer verify-attestation promotion.intoto.json --pubkey <release_pub_hex> --run-dir runs/<run_id>  # also match the bytes
```

An unverifiable run is never attested. Use a release key separate from the Auditor key: the attestation states that
this verified run produced these bytes, and the verdicts inside it stay signed by the Auditor.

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
evidence-bundle roundtrip.

CI runs the scorecard and a dependency audit (`pip-audit`) on every push, with every warning treated as an error
(`filterwarnings = ["error"]`, bandit at all severities). It also rehearses the release on every push:

* it builds the sdist and wheel and fails on any build warning;
* it installs the wheel into a clean virtualenv and runs `scripts/smoke_cli.sh`, which drives every CLI command from
  outside the source tree and asserts each exit code, with `PYTHONWARNINGS=error`;
* it generates the SBOM;
* it builds the container, checks that it runs as a non-root user, and runs the same smoke test inside it
  (`IMAGE=... scripts/smoke_cli.sh`).

Tagging `v*` on `main` (or running the Release workflow manually) repeats all of this and attaches the wheel, the
readiness report, a CycloneDX SBOM and `SHA256SUMS`. Promote a tag only when the scorecard is green.
