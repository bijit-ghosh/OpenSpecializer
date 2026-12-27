#!/usr/bin/env bash
# End-to-end smoke test of every CLI command against an *installed* openspecializer (wheel or
# container), run from a scratch directory outside the source tree. Every step asserts its
# exact exit code; any deviation fails the script.
#
#   scripts/smoke_cli.sh [CONFIG]      (default: configs/support_triage.yaml)
#   IMAGE=openspecializer:dev scripts/smoke_cli.sh   (runs every command inside the container)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_SRC="$(cd "$(dirname "${1:-$REPO/configs/support_triage.yaml}")" && pwd)/$(basename "${1:-configs/support_triage.yaml}")"
read -r -a OS <<<"${OS:-openspecializer}"  # the command, as an array (may be several words)
PY="${PY:-python3}"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
if [[ -n "${IMAGE:-}" ]]; then
  # Mount the scratch dir at the same path so run directories printed by the container resolve here.
  OS=(docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$W:$W" -w "$W" "$IMAGE")
fi
cd "$W"
STEP=0

expect() {  # expect CODE description -- command...
  local want="$1" what="$2"; shift 3
  STEP=$((STEP + 1))
  set +e
  "$@" >"$W/out.$STEP" 2>"$W/err.$STEP"
  local got=$?
  set -e
  if [[ "$got" != "$want" ]]; then
    echo "FAIL [$STEP] $what: exit $got, expected $want" >&2
    echo "--- stdout" >&2; tail -n 30 "$W/out.$STEP" >&2
    echo "--- stderr" >&2; tail -n 30 "$W/err.$STEP" >&2
    exit 1
  fi
  printf 'ok   [%02d] %s\n' "$STEP" "$what"
}
check() {  # check description -- command...: a post-condition on the previous step
  local what="$1"; shift 2
  if ! "$@" >/dev/null 2>&1; then
    echo "FAIL [$STEP] post-condition: $what" >&2
    tail -n 30 "$W/out.$STEP" >&2
    exit 1
  fi
}
last() { cat "$W/out.$STEP"; }
no_traceback() { ! grep -q "Traceback" "$W/err.$STEP" && grep -q "^error: " "$W/err.$STEP"; }
field() { "$PY" -c "import json,sys; print(json.load(sys.stdin)$1)"; }
pubkey() { "$PY" -c "import json,pathlib,sys; print(json.loads(pathlib.Path(sys.argv[1]).read_text())['public_key_hex'])" "$1"; }

cp "$CONFIG_SRC" config.yaml

# --- keys and data ---------------------------------------------------------------------------
expect 0 "version" -- "${OS[@]}" --version
expect 0 "keygen auditor" -- "${OS[@]}" keygen --out auditor.pem
last >auditor.json
expect 1 "keygen refuses to overwrite" -- "${OS[@]}" keygen --out auditor.pem
expect 0 "keygen release" -- "${OS[@]}" keygen --out release.pem
last >release.json
expect 0 "keygen approver" -- "${OS[@]}" keygen --out approver.pem
last >approver.json
AUD="$(pubkey auditor.json)"; REL="$(pubkey release.json)"; APR="$(pubkey approver.json)"
expect 1 "plan pre-flight reports missing data" -- "${OS[@]}" plan --config config.yaml
check "missing dataset is named" -- grep -q "dataset file not found" "$W/out.$STEP"
expect 0 "synth demo data" -- "${OS[@]}" synth --out examples/data
expect 0 "plan" -- "${OS[@]}" plan --config config.yaml
expect 0 "doctor (healthy)" -- "${OS[@]}" doctor --key auditor.pem --config config.yaml --workdir runs
check "doctor says healthy" -- grep -q -- "-> healthy" "$W/out.$STEP"
cp auditor.pem exposed.pem && chmod 644 exposed.pem
expect 1 "doctor flags a world-readable key" -- "${OS[@]}" doctor --key exposed.pem --workdir runs
check "doctor gives the fix" -- grep -q "chmod 600" "$W/out.$STEP"

# --- misuse gives one actionable line, never a traceback -------------------------------------
expect 1 "error: not a run directory" -- "${OS[@]}" status no-such-run
check "one-line error" -- no_traceback
printf 'name: x\nseed: [unclosed\n' >broken.yaml
expect 1 "error: malformed YAML" -- "${OS[@]}" plan --config broken.yaml
check "names line and column" -- grep -q "line 3, column 1" "$W/err.$STEP"
sed 's/^seed:/seeed:/' config.yaml >typo.yaml
expect 1 "error: typo in config" -- "${OS[@]}" plan --config typo.yaml
check "suggests the right field" -- grep -q "did you mean 'seed'" "$W/err.$STEP"
echo garbage >garbage.pem
expect 1 "error: unusable key file" -- "${OS[@]}" run --config config.yaml --key garbage.pem --workdir runs
check "one-line error" -- no_traceback

# --- a governed run ----------------------------------------------------------------------------
expect 0 "run (promotes)" -- "${OS[@]}" run --config config.yaml --workdir runs --key auditor.pem
RUN="$(last | field "['run_dir']")"
check "run completed" -- test "$(last | field "['final_state']")" = COMPLETED
expect 0 "verify (pinned key)" -- "${OS[@]}" verify "$RUN" --pubkey "$AUD"
expect 1 "verify rejects an untrusted key" -- "${OS[@]}" verify "$RUN" --pubkey "$REL"
expect 0 "verify with a rotated key set" -- "${OS[@]}" verify "$RUN" --pubkey "$REL,$AUD"
expect 0 "replay is bit-for-bit" -- "${OS[@]}" replay "$RUN" --key auditor.pem
expect 0 "status" -- "${OS[@]}" status "$RUN"
check "status is COMPLETED" -- test "$(last | field "['state']")" = COMPLETED
expect 0 "explain" -- "${OS[@]}" explain "$RUN"
check "explain says promoted" -- grep -q "promoted" "$W/out.$STEP"
expect 0 "explain --json" -- "${OS[@]}" explain "$RUN" --json
expect 0 "metrics" -- "${OS[@]}" metrics "$RUN" --out metrics.prom
check "metrics expose the run state" -- grep -q 'openspecializer_run_state{.*state="COMPLETED"} 1' metrics.prom
expect 0 "report (markdown)" -- "${OS[@]}" report "$RUN" --out MODEL_CARD.md
check "model card has a title" -- grep -q "^# " MODEL_CARD.md
expect 0 "report (json)" -- "${OS[@]}" report "$RUN" --format json
expect 0 "power" -- "${OS[@]}" power --effect 0.05 --discordance 0.2
expect 0 "cascade" -- "${OS[@]}" cascade "$RUN"

# --- evidence and provenance -----------------------------------------------------------------
expect 0 "bundle" -- "${OS[@]}" bundle "$RUN" --out a.tar.gz
expect 0 "bundle again" -- "${OS[@]}" bundle "$RUN" --out b.tar.gz
check "bundles are byte-identical" -- cmp -s a.tar.gz b.tar.gz
expect 0 "verify a bundle" -- "${OS[@]}" verify a.tar.gz --pubkey "$AUD"
expect 0 "attest" -- "${OS[@]}" attest "$RUN" --key release.pem --out att.json
expect 0 "verify-attestation (+run dir, promoted)" -- \
  "${OS[@]}" verify-attestation att.json --pubkey "$REL" --run-dir "$RUN" --require-promoted
expect 1 "verify-attestation rejects an untrusted key" -- "${OS[@]}" verify-attestation att.json --pubkey "$AUD"

# --- tamper detection ------------------------------------------------------------------------
cp -R "$RUN" tampered
"$PY" - tampered/transitions.jsonl <<'EOF'
import sys
p = sys.argv[1]
from pathlib import Path
lines = Path(p).read_text().splitlines()
lines[1] = lines[1].replace('"HYGIENE"', '"BASELINE_EVAL"', 1)
Path(p).write_text("\n".join(lines) + "\n")
EOF
expect 1 "verify detects a tampered log" -- "${OS[@]}" verify tampered --pubkey "$AUD"

# --- registry and continuous specialization --------------------------------------------------
expect 0 "registry register" -- "${OS[@]}" registry register "$RUN" --registry reg.jsonl --auditor-pubkey "$REL,$AUD"
expect 1 "registry refuses a duplicate" -- "${OS[@]}" registry register "$RUN" --registry reg.jsonl --auditor-pubkey "$AUD"
expect 0 "registry show" -- "${OS[@]}" registry show --registry reg.jsonl
expect 0 "registry history" -- "${OS[@]}" registry history --registry reg.jsonl
expect 0 "registry verify" -- "${OS[@]}" registry verify --registry reg.jsonl
expect 0 "cycle on a fresh registry" -- "${OS[@]}" cycle --config config.yaml --registry reg2.jsonl --workdir cyc --key auditor.pem
CYC="$(last | field "['run_dir']")"
expect 0 "diff two runs" -- "${OS[@]}" diff "$RUN" "$CYC"

# --- human approval: pause, veto-free approval, resume ----------------------------------------
"$PY" - config.yaml "$APR" <<'EOF'
import sys, yaml
p, apr = sys.argv[1], sys.argv[2]
from pathlib import Path
cfg = yaml.safe_load(Path(p).read_text())
cfg["name"] = "support-triage-approved"
cfg["governance"] = {"approvers": [apr], "quorum": 1}
Path("approval.yaml").write_text(yaml.safe_dump(cfg))
EOF
expect 5 "run pauses for approval" -- "${OS[@]}" run --config approval.yaml --workdir appr --key auditor.pem
ARUN="$(last | field "['run_dir']")"
expect 0 "status shows the pending approval" -- "${OS[@]}" status "$ARUN"
expect 1 "approve refuses a non-approver key" -- "${OS[@]}" approve "$ARUN" --key release.pem
expect 0 "approve" -- "${OS[@]}" approve "$ARUN" --key approver.pem --comment "smoke test"
expect 0 "resume completes" -- "${OS[@]}" run --config approval.yaml --workdir appr --key auditor.pem
check "approved run completed" -- test "$(last | field "['final_state']")" = COMPLETED
expect 0 "verify the approved run" -- "${OS[@]}" verify "$ARUN" --pubkey "$AUD"

# --- runtime governance gates ----------------------------------------------------------------
expect 0 "readiness (runtime gates)" -- "${OS[@]}" readiness

echo "smoke: all $STEP steps passed"
