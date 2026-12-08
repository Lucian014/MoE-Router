#!/usr/bin/env bash
#
# smoke-test.sh -- check that an installed moe-router release works, up to the model servers.
#
#   charts/moe-router/ci/smoke-test.sh <namespace> [release]
#
# Needs the release installed with auth.mode trusted and memory on (ci/ci-values.yaml): the router
# pod ready (schema migrated, classifiers loaded), then over HTTP: keys, the
# routing decision of a prompt, conversations and their owners. Sends nothing to a model.
# Used by CI (.github/workflows/ci.yml, job `chart-install`); works on any cluster. Prints
# diagnostics and exits non-zero on the first failure.
set -euo pipefail

NS="${1:?usage: smoke-test.sh <namespace> [release]}"
REL="${2:-moe}"
TIMEOUT="${TIMEOUT:-900s}"
PORT="${PORT:-18080}"
URL="localhost:$PORT"

step() { echo; echo "=== $*"; }
fail() { echo "FAILED: $*"; false; }

diagnostics() {
    echo; echo "=================== FAILED: diagnostics ==================="
    kubectl get pods,pvc,svc -n "$NS" -o wide || true
    kubectl get events -n "$NS" --sort-by=.lastTimestamp | tail -30 || true
    for pod in $(kubectl get pods -n "$NS" -o name 2>/dev/null); do
        echo "--- logs $pod"
        kubectl logs -n "$NS" "$pod" --all-containers --tail=60 2>&1 || true
    done
}
trap diagnostics ERR

step "Postgres"
kubectl rollout status -n "$NS" statefulset/"$REL"-postgres --timeout="$TIMEOUT"

step "router (migrations, classifiers loaded)"
kubectl rollout status -n "$NS" deployment/"$REL"-router --timeout="$TIMEOUT"

step "over HTTP"
kubectl port-forward -n "$NS" svc/"$REL"-router "$PORT":8080 >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do curl -sf "$URL/health" >/dev/null && break; sleep 1; done
curl -sf "$URL/ready"; echo

ANA="authorization: Bearer ci-key-ana-$RANDOM"
ION="authorization: Bearer ci-key-ion-$RANDOM"
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }

[ "$(code "$URL/v1/models")" = 401 ] || fail "/v1/models without a key is not 401"
curl -sf "$URL/v1/models" -H "$ANA" | python3 -c "
import json, sys
names = [m['id'] for m in json.load(sys.stdin)['data']]
assert 'general' in names and 'coder' in names, names
print('models:', names)"

step "a routing decision (the classifiers)"
curl -sf "$URL/v1/route" -H "$ANA" -H 'content-type: application/json' \
    -d '{"prompt": "Write a Python function that merges two sorted lists"}' | python3 -c "
import json, sys
r = json.load(sys.stdin)
assert r['category'] in ('coding', 'math'), r
print(f\"{r['category']}/{r['complexity']} -> {r['model']} ({r['classify_ms']} ms)\")"

step "conversations: made, listed, only their user's"
CID=$(curl -sf -X POST "$URL/v1/conversations" -H "$ANA" -H 'content-type: application/json' \
    -d '{"title": "smoke"}' | python3 -c "import json, sys; print(json.load(sys.stdin)['id'])")
curl -sf "$URL/v1/conversations" -H "$ANA" | python3 -c "
import json, sys
ids = [c['id'] for c in json.load(sys.stdin)['data']]
assert '$CID' in ids, ids
print('listed', '$CID')"
[ "$(code "$URL/v1/conversations/$CID" -H "$ION")" = 404 ] || fail "another key sees the conversation"
[ "$(code -X DELETE "$URL/v1/conversations/$CID" -H "$ANA")" = 200 ] || fail "delete"

echo; echo "=== smoke test passed"
