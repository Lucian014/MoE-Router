#!/usr/bin/env bash
# The load test scenarios of README.md, one after the other (from the repo root). On the A100,
# through `scripts/a100/vllm_models.py run ... -- bash scripts/load_test/scenarios.sh`, which
# frees the GPU when this ends. USERS / REQUESTS / PYTHON override the defaults.
set -u
cd "$(dirname "$0")/../.."
PY=${PYTHON:-.venv/bin/python}
USERS=${USERS:-1 2 4 8 16}
REQUESTS=${REQUESTS:-3}
failed=0

echo "== scenario 1: one model (summarization -> qwen2.5:3b)"
# shellcheck disable=SC2086  # USERS is a list
$PY scripts/load_test/load_test.py --prompts scripts/load_test/prompts-summarization.txt \
    --warmup 1 --users $USERS --requests "$REQUESTS" --fresh || failed=1

echo "== scenario 2: mixed domains"
# shellcheck disable=SC2086
$PY scripts/load_test/load_test.py --warmup 3 --users $USERS --requests "$REQUESTS" --fresh || failed=1

echo "== 409: one request at a time per conversation"
$PY scripts/load_test/load_test.py --users 4 --requests 1 --same-conversation || failed=1

exit $failed
